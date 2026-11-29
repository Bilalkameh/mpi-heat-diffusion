#include <mpi.h>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>  // mkstemp, close (Ubuntu and macOS)

std::size_t idx(std::size_t i, std::size_t j, std::size_t width) {
    return j * width + i;
}

double exact_v(double x, double y, double t) {
    const double pi = std::acos(-1.0);
    return std::sin(pi * x) * std::sin(pi * y) * std::exp(-2.0 * pi * pi * t);
}

struct Options {
    bool dump_strips = false;
    bool check_halo = false;
    bool dump_block_topology = false;
    bool dump_block_init = false;
    std::string check_block_halos;
    std::string decomp = "serial";
    char case_id = 'V';
    std::size_t N = 2;
    double r = 0.2;
    std::optional<int> steps;
    std::optional<double> target_time;
    std::optional<std::string> output;
};

int nonnegative_integer(const std::string& option, const std::string& value) {
    int number = 0;
    const char* end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, number);
    if (ec != std::errc{} || ptr != end || number < 0)
        throw std::invalid_argument(option + " needs a nonnegative integer");
    return number;
}

double finite_number(const std::string& option, const std::string& value) {
    char* end = nullptr;
    errno = 0;
    const double number = std::strtod(value.c_str(), &end);
    if (end == value.c_str() || *end != '\0' || !std::isfinite(number)
        || (errno == ERANGE && number == 0.0))
        throw std::invalid_argument(option + " needs a representable finite number");
    return number;
}

Options parse_options(int argc, char* argv[]) {
    Options opt;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string option = argv[arg];
        if (option == "--dump-block-topology") {
            opt.dump_block_topology = true;
            continue;
        }
        if (option == "--dump-block-init") {
            opt.dump_block_init = true;
            continue;
        }
        if (option == "--dump-strips") {
            opt.dump_strips = true;
            continue;
        }
        if (option == "--check-halo") {
            opt.check_halo = true;
            continue;
        }
        if (arg + 1 >= argc)
            throw std::invalid_argument("Missing value for " + option);
        const std::string value = argv[++arg];
        if (option == "--case") {
            if (value != "1" && value != "2" && value != "V")
                throw std::invalid_argument("--case must be 1, 2, or V");
            opt.case_id = value[0];
        } else if (option == "--N") {
            opt.N = static_cast<std::size_t>(nonnegative_integer(option, value));
            if (opt.N == 0)
                throw std::invalid_argument("--N must be at least 1");
        } else if (option == "--steps") {
            opt.steps = nonnegative_integer(option, value);
        } else if (option == "--T") {
            opt.target_time = finite_number(option, value);
            if (*opt.target_time < 0.0)
                throw std::invalid_argument("--T must be nonnegative");
        } else if (option == "--r") {
            opt.r = finite_number(option, value);
            if (opt.r <= 0.0)
                throw std::invalid_argument("--r must be positive");
#ifndef HEAT_INSTABILITY_DEMO
            if (opt.r > 0.25)
                throw std::invalid_argument("r=" + value + " exceeds the 2D stability limit of 0.25");
#endif
        } else if (option == "--decomp") {
            if (value != "serial" && value != "strips" && value != "blocks")
                throw std::invalid_argument("--decomp must be serial, strips, or blocks");
            opt.decomp = value;
        } else if (option == "--check-block-halos") {
            if (value != "rows" && value != "columns" && value != "both")
                throw std::invalid_argument("--check-block-halos must be rows, columns, or both");
            opt.check_block_halos = value;
        } else if (option == "--out") {
            if (value.empty())
                throw std::invalid_argument("--out needs a file name");
            opt.output = value;
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    if (opt.steps && opt.target_time)
        throw std::invalid_argument("Choose either --steps or --T");
    if (opt.decomp != "strips" && (opt.dump_strips || opt.check_halo))
        throw std::invalid_argument("Strip diagnostics require --decomp strips");
    if ((opt.dump_block_topology || opt.dump_block_init ||
         !opt.check_block_halos.empty()) &&
        opt.decomp != "blocks")
        throw std::invalid_argument("Block diagnostics require --decomp blocks");
    return opt;
}

struct TimeGrid {
    int steps;
    double dt;
    double r_actual;
    double final_time;
};

TimeGrid choose_time_grid(const Options& opt, double h) {
    const double h_squared = h * h;
    const double dt_limit = opt.r * h_squared;  // r = alpha * dt / h^2, alpha = 1
    if (dt_limit == 0.0)
        throw std::invalid_argument("--r is too small for this grid");
    if (!opt.target_time) {
        const int steps = opt.steps.value_or(2);
        const double final_time = steps * dt_limit;
        if (!std::isfinite(final_time))
            throw std::invalid_argument("Final time exceeds the range of a double");
        return {steps, dt_limit, opt.r, final_time};
    }

    const double T = *opt.target_time;
    if (T == 0.0)
        return {0, 0.0, 0.0, 0.0};
    const double count = std::max(1.0, std::ceil(T / dt_limit));
    if (count > std::numeric_limits<int>::max())
        throw std::invalid_argument("Too many time steps; choose a smaller --T");
    int steps = static_cast<int>(count);
    double dt = T / steps;
    if (dt / h_squared > opt.r) {  // Protect the requested bound against rounding.
        if (steps == std::numeric_limits<int>::max())
            throw std::invalid_argument("Too many time steps; choose a smaller --T");
        dt = T / ++steps;
    }
    if (dt == 0.0)
        throw std::invalid_argument("Time step is too small to represent");
    return {steps, dt, dt / h_squared, T};
}

// Write a complete little-endian binary64 field before replacing the destination.
void write_field(const std::string& path, const std::vector<double>& field) {
    static_assert(CHAR_BIT == 8 && sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "The file format requires IEEE 754 binary64 doubles");
    std::string temporary = path + ".tmp.XXXXXX";
    const int fd = mkstemp(temporary.data());
    if (fd == -1)
        throw std::runtime_error("Cannot create output for " + path + ": " + std::strerror(errno));
    std::FILE* file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        std::remove(temporary.c_str());
        throw std::runtime_error("Cannot open output stream for " + path);
    }

    const std::uint16_t one = 1;
    bool ok = true;
    if (*reinterpret_cast<const unsigned char*>(&one) == 1) {
        ok = std::fwrite(field.data(), sizeof(double), field.size(), file) == field.size();
    } else {
        for (double u : field) {
            std::uint64_t bits;
            std::memcpy(&bits, &u, sizeof(bits));
            unsigned char bytes[8];
            for (int k = 0; k < 8; ++k)
                bytes[k] = static_cast<unsigned char>(bits >> (8 * k));
            if (std::fwrite(bytes, 1, 8, file) != 8) {
                ok = false;
                break;
            }
        }
    }
    if (std::fclose(file) != 0)
        ok = false;
    if (!ok || std::rename(temporary.c_str(), path.c_str()) != 0) {
        std::remove(temporary.c_str());
        throw std::runtime_error("Could not finish writing " + path);
    }
}

// Only owned interior points are written. The old field supplies all five inputs.
void update_owned_rows(const std::vector<double>& current, std::vector<double>& next,
                       std::size_t width, std::size_t local_rows, double r_actual) {
    for (std::size_t j = 1; j <= local_rows; ++j) {
        for (std::size_t i = 1; i < width - 1; ++i) {
            const auto center = idx(i, j, width);
            const double neighbors =
                current[idx(i - 1, j, width)] + current[idx(i + 1, j, width)]
              + current[idx(i, j - 1, width)] + current[idx(i, j + 1, width)];
            next[center] = current[center]
                + r_actual * (neighbors - 4.0 * current[center]);
        }
    }
}

void print_run_summary(const Options& opt, const TimeGrid& time, int workers,
                       double total, double compute, double communication) {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "decomp=" << opt.decomp << " P=" << workers
              << " case=" << opt.case_id << " N=" << opt.N
              << " steps=" << time.steps << " r_requested=" << opt.r
              << " r_actual=" << time.r_actual << " dt=" << time.dt
              << " final_time=" << time.final_time
              << " t_total=" << total
              << " t_comp=" << compute
              << " t_comm=" << communication;
}

// Called by the one serial worker or by rank 0 after parallel reconstruction.
void report_result(const Options& opt, const TimeGrid& time, const std::vector<double>& field,
                   int workers, double total, double compute, double communication) {
    const std::size_t N = opt.N;
    if (opt.output)
        write_field(*opt.output, field);
    print_run_summary(opt, time, workers, total, compute, communication);

    if (opt.case_id == 'V') {
        const double h = 1.0 / static_cast<double>(N);
        const std::size_t width = N + 1;
        double max_error = 0.0;
        double sum_squared_error = 0.0;
        for (std::size_t j = 0; j < width; ++j) {
            for (std::size_t i = 0; i < width; ++i) {
                const bool boundary = (i == 0 || i == N || j == 0 || j == N);
                const double exact = boundary ? 0.0 : exact_v(i * h, j * h, time.final_time);
                const double error = field[idx(i, j, width)] - exact;
                max_error = std::max(max_error, std::abs(error));
                sum_squared_error += error * error;
            }
        }
        std::cout << " err_inf=" << max_error
                  << " err_l2_h=" << std::sqrt(h * h * sum_squared_error);
    }
    std::cout << '\n';
}

void solve_serial(const Options& opt) {
    const std::size_t N = opt.N;
    const std::size_t width = N + 1;
    const double h = 1.0 / static_cast<double>(N);
    const TimeGrid time = choose_time_grid(opt, h);
    if (width > std::vector<double>().max_size() / width)
        throw std::length_error("Grid is too large");
    std::vector<double> current(width * width, 0.0);

    if (opt.case_id == 'V') {
        for (std::size_t j = 1; j < N; ++j)
            for (std::size_t i = 1; i < N; ++i)
                current[idx(i, j, width)] = exact_v(i * h, j * h, 0.0);
    } else {
        for (std::size_t k = 0; k < width; ++k) {
            current[idx(k, 0, width)] = 1.0;
            current[idx(k, N, width)] = 1.0;
            if (opt.case_id == '1') {
                current[idx(0, k, width)] = 1.0;
                current[idx(N, k, width)] = 1.0;
            }
        }
    }

    std::vector<double> next = current;  // Set the boundaries in both buffers once.
    const double r_actual = time.r_actual;
    const auto start = std::chrono::steady_clock::now();
    for (int step = 0; step < time.steps; ++step) {
        update_owned_rows(current, next, width, N - 1, r_actual);
        current.swap(next);
    }
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();

    report_result(opt, time, current, 1, seconds, seconds, 0.0);
}

// Small-grid diagnostic. One line contains all columns of one local row.
void dump_rows(const std::vector<double>& grid, const char* name, int rank,
               std::size_t width, std::size_t first, std::size_t local_rows) {
    for (std::size_t j = 0; j < local_rows + 2; ++j) {
        std::ostringstream line;
        line << std::setprecision(std::numeric_limits<double>::max_digits10)
             << "rank=" << rank << " buffer=" << name << " local=" << j
             << " global=" << first - 1 + j << " values=";
        for (std::size_t i = 0; i < width; ++i) {
            if (i != 0) line << ',';
            line << grid[idx(i, j, width)];
        }
        line << '\n';
        std::fputs(line.str().c_str(), stdout);
    }
}

void exchange_halos(std::vector<double>& grid, std::size_t width,
                    std::size_t local_rows, int below, int above) {
    const int count = static_cast<int>(width);  // checked before allocation
    const int upward = 0, downward = 1;
    // Upward traffic: send the highest owned row; receive the lower ghost.
    MPI_Sendrecv(&grid[idx(0, local_rows, width)], count, MPI_DOUBLE, above, upward,
                 &grid[idx(0, 0, width)],          count, MPI_DOUBLE, below, upward,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Downward traffic: send the lowest owned row; receive the upper ghost.
    MPI_Sendrecv(&grid[idx(0, 1, width)],              count, MPI_DOUBLE, below, downward,
                 &grid[idx(0, local_rows + 1, width)], count, MPI_DOUBLE, above, downward,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

// Test the real exchange independently of the symmetric initial temperature fields.
void check_halo_markers(std::size_t width, std::size_t first, std::size_t local_rows,
                        int below, int above) {
    std::vector<double> markers((local_rows + 2) * width, -1.0);
    for (std::size_t j = 1; j <= local_rows; ++j) {
        const std::size_t global_j = first + j - 1;
        for (std::size_t i = 0; i < width; ++i)
            markers[idx(i, j, width)] = static_cast<double>(global_j) * width + i;
    }

    exchange_halos(markers, width, local_rows, below, above);
    for (std::size_t j = 0; j < local_rows + 2; ++j) {
        const bool outside = (j == 0 && below == MPI_PROC_NULL)
                          || (j == local_rows + 1 && above == MPI_PROC_NULL);
        const std::size_t global_j = first - 1 + j;
        for (std::size_t i = 0; i < width; ++i) {
            const double expected = outside ? -1.0 : static_cast<double>(global_j) * width + i;
            if (markers[idx(i, j, width)] != expected)
                throw std::runtime_error("halo marker mismatch at global row "
                                         + std::to_string(global_j) + ", column " + std::to_string(i));
        }
    }
}

struct Strip {
    std::size_t first, rows;
};

Strip strip_for_rank(std::size_t interior, int rank, int size) {
    const auto p = static_cast<std::size_t>(size);
    const auto k = static_cast<std::size_t>(rank);
    const auto base = interior / p;
    const auto extra = interior % p;
    return {1 + k * base + std::min(k, extra), base + (k < extra ? 1 : 0)};
}

std::vector<double> initial_strip(const Options& opt, const Strip& strip, int below, int above) {
    if (strip.rows == 0) return {};
    const std::size_t width = opt.N + 1;
    const std::size_t local_rows = strip.rows;
    const std::size_t first = strip.first;
    if (local_rows + 2 > std::vector<double>().max_size() / width)
        throw std::length_error("Local strip is too large");
    std::vector<double> current((local_rows + 2) * width, std::numeric_limits<double>::quiet_NaN());
    const double h = 1.0 / static_cast<double>(opt.N);
    for (std::size_t j = 0; j < local_rows + 2; ++j) {
        const std::size_t global_j = first - 1 + j;
        // Only the neighbor supplies the initial contents of an internal ghost.
        if ((j == 0 && below != MPI_PROC_NULL) || (j == local_rows + 1 && above != MPI_PROC_NULL))
            continue;

        const bool horizontal_edge = global_j == 0 || global_j == opt.N;
        for (std::size_t i = 0; i < width; ++i) {
            const bool vertical_edge = i == 0 || i == opt.N;
            double value = 0.0;
            if (opt.case_id == 'V') {
                if (!horizontal_edge && !vertical_edge)
                    value = exact_v(i * h, global_j * h, 0.0);
            } else if (horizontal_edge || (opt.case_id == '1' && vertical_edge)) {
                value = 1.0;
            }
            current[idx(i, j, width)] = value;
        }
    }

    return current;
}

std::vector<double> gather_field(const Options& opt, const std::vector<double>& current,
                                 std::size_t local_rows, int rank, int size) {
    const std::size_t width = opt.N + 1;
    std::vector<double> field;
    std::vector<int> counts, offsets;
    if (rank == 0) {
        if (width > field.max_size() / width)
            throw std::length_error("Global grid is too large");
        field.resize(width * width);
        const double boundary = opt.case_id == 'V' ? 0.0 : 1.0;
        std::fill_n(field.begin(), width, boundary);
        std::fill_n(field.end() - width, width, boundary);

        counts.resize(size);
        offsets.resize(size);
        for (int source = 0; source < size; ++source) {
            const Strip strip = strip_for_rank(opt.N - 1, source, size);
            counts[source] = static_cast<int>(strip.rows);
            offsets[source] = static_cast<int>(strip.first);
        }
    }

    // In units of complete rows, counts and offsets fit int even on large grids.
    MPI_Datatype row;
    MPI_Type_contiguous(static_cast<int>(width), MPI_DOUBLE, &row);
    MPI_Type_commit(&row);
    const double dummy = 0.0;
    const double* owned = local_rows ? current.data() + width : &dummy;
    MPI_Gatherv(owned, static_cast<int>(local_rows), row,
                field.data(), counts.data(), offsets.data(), row, 0, MPI_COMM_WORLD);
    MPI_Type_free(&row);
    return field;
}

void solve_strips(const Options& opt, int rank, int size) {
    const std::size_t width = opt.N + 1;
    if (width > static_cast<std::size_t>(INT_MAX))
        throw std::length_error("One halo row exceeds the MPI count limit");
    const TimeGrid time = choose_time_grid(opt, 1.0 / static_cast<double>(opt.N));

    const Strip strip = strip_for_rank(opt.N - 1, rank, size);
    const std::size_t local_rows = strip.rows;
    const std::size_t last = strip.first + local_rows - 1;
    const int below = (local_rows && strip.first > 1) ? rank - 1 : MPI_PROC_NULL;
    const int above = (local_rows && last < opt.N - 1) ? rank + 1 : MPI_PROC_NULL;
    std::vector<double> current = initial_strip(opt, strip, below, above);
    std::vector<double> next = current;
    if (opt.check_halo) {
        if (local_rows)
            check_halo_markers(width, strip.first, local_rows, below, above);
        std::printf("rank=%d marker=PASS\n", rank);
    }

    // Accumulate rank-local times; exclude setup, diagnostics, gather and output.
    double compute = 0.0, communication = 0.0, elapsed = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    if (local_rows) {
        const double start = MPI_Wtime();
        for (int step = 0; step < time.steps; ++step) {
            const double begin_exchange = MPI_Wtime();
            exchange_halos(current, width, local_rows, below, above);
            const double begin_compute = MPI_Wtime();
            update_owned_rows(current, next, width, local_rows, time.r_actual);
            current.swap(next);
            communication += begin_compute - begin_exchange;
            compute += MPI_Wtime() - begin_compute;
        }
        elapsed = MPI_Wtime() - start;
    }
    const double local_times[] = {elapsed, compute, communication};
    double max_times[3] = {};
    MPI_Reduce(local_times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (opt.dump_strips) {
        const auto lower = below == MPI_PROC_NULL ? "null" : std::to_string(below);
        const auto upper = above == MPI_PROC_NULL ? "null" : std::to_string(above);
        std::printf("rank=%d P=%d N=%zu local_rows=%zu first=%zu last=%zu below=%s above=%s\n",
                    rank, size, opt.N, local_rows, strip.first, last, lower.c_str(), upper.c_str());
        if (local_rows) {
            // After the swap, refresh final ghosts for inspection only.
            exchange_halos(current, width, local_rows, below, above);
            dump_rows(current, "current", rank, width, strip.first, local_rows);
            dump_rows(next, "next", rank, width, strip.first, local_rows);
        }
    }

    std::vector<double> field;
    if (opt.output || opt.case_id == 'V')
        field = gather_field(opt, current, local_rows, rank, size);
    if (rank == 0)
        report_result(opt, time, field, size, max_times[0], max_times[1], max_times[2]);
}

void initialize_block(const Options& opt, const Strip& columns,
                      const Strip& rows, std::size_t width,
                      std::vector<double>& grid) {
    const std::size_t nx = columns.rows;
    const std::size_t ny = rows.rows;
    const double h = 1.0 / static_cast<double>(opt.N);

    for (std::size_t j = 0; j <= ny + 1; ++j) {
        for (std::size_t i = 0; i <= nx + 1; ++i) {
            const bool ghost_col = i == 0 || i == nx + 1;
            const bool ghost_row = j == 0 || j == ny + 1;
            if (ghost_col && ghost_row)
                continue;

            const std::size_t global_i = columns.first - 1 + i;
            const std::size_t global_j = rows.first - 1 + j;
            const bool x_edge = global_i == 0 || global_i == opt.N;
            const bool y_edge = global_j == 0 || global_j == opt.N;

            double value = 0.0;
            if (ghost_col || ghost_row) {
                if (!x_edge && !y_edge)
                    continue;
                if (opt.case_id == '1' || (opt.case_id == '2' && y_edge))
                    value = 1.0;
            } else if (opt.case_id == 'V') {
                value = exact_v(global_i * h, global_j * h, 0.0);
            }

            grid[idx(i, j, width)] = value;
        }
    }
}

void dump_block_initial_field(const std::vector<double>& grid, const char* buffer,
                              int rank, const Strip& columns, const Strip& rows) {
    std::ostringstream line;
    line << std::setprecision(std::numeric_limits<double>::max_digits10)
         << "BLOCK_INIT rank=" << rank << " buffer=" << buffer
         << " nx=" << columns.rows << " ny=" << rows.rows
         << " x_first=" << columns.first << " y_first=" << rows.first
         << " values=";

    for (std::size_t k = 0; k < grid.size(); ++k) {
        if (k != 0) line << ',';
        line << grid[k];
    }
    line << '\n';
    std::fputs(line.str().c_str(), stdout);
}

void exchange_block_rows(std::vector<double>& grid, std::size_t width,
                         std::size_t nx, std::size_t ny,
                         int below, int above, MPI_Comm cart) {
    const int count = static_cast<int>(nx);

    MPI_Sendrecv(&grid[idx(1, ny, width)], count, MPI_DOUBLE, above, 0,
                 &grid[idx(1, 0, width)], count, MPI_DOUBLE, below, 0,
                 cart, MPI_STATUS_IGNORE);

    MPI_Sendrecv(&grid[idx(1, 1, width)], count, MPI_DOUBLE, below, 1,
                 &grid[idx(1, ny + 1, width)], count, MPI_DOUBLE, above, 1,
                 cart, MPI_STATUS_IGNORE);
}

void exchange_block_columns(std::vector<double>& grid, std::size_t width,
                            std::size_t nx, int left, int right,
                            MPI_Datatype column_type, MPI_Comm cart) {
    MPI_Sendrecv(&grid[idx(nx, 1, width)], 1, column_type, right, 2,
                 &grid[idx(0, 1, width)], 1, column_type, left, 2,
                 cart, MPI_STATUS_IGNORE);

    MPI_Sendrecv(&grid[idx(1, 1, width)], 1, column_type, left, 3,
                 &grid[idx(nx + 1, 1, width)], 1, column_type, right, 3,
                 cart, MPI_STATUS_IGNORE);
}

double expected_block_marker(std::size_t N, const Strip& columns,
                             const Strip& rows, std::size_t i, std::size_t j,
                             bool rows_exchanged, bool columns_exchanged) {
    const bool ghost_col = i == 0 || i == columns.rows + 1;
    const bool ghost_row = j == 0 || j == rows.rows + 1;
    const double unset = std::numeric_limits<double>::quiet_NaN();

    if (ghost_col && ghost_row)
        return unset;

    const std::size_t global_i = columns.first - 1 + i;
    const std::size_t global_j = rows.first - 1 + j;
    const double marker = 1.0 + static_cast<double>(global_j) * (N + 1) + global_i;

    if (global_i == 0 || global_i == N || global_j == 0 || global_j == N)
        return -marker;

    if ((ghost_row && !rows_exchanged) || (ghost_col && !columns_exchanged))
        return unset;

    return marker;
}

void verify_block_markers(const std::vector<double>& markers, std::size_t N,
                          const Strip& columns, const Strip& rows,
                          std::size_t width, std::size_t height,
                          bool rows_exchanged, bool columns_exchanged) {
    for (std::size_t j = 0; j < height; ++j) {
        for (std::size_t i = 0; i < width; ++i) {
            const double expected = expected_block_marker(
                N, columns, rows, i, j, rows_exchanged, columns_exchanged);
            const double actual = markers[idx(i, j, width)];

            if (std::isnan(expected) ? !std::isnan(actual) : actual != expected) {
                throw std::runtime_error(
                    "Block marker mismatch at local (" + std::to_string(i) + "," +
                    std::to_string(j) + "): expected " + std::to_string(expected) +
                    ", got " + std::to_string(actual));
            }
        }
    }
}

struct GatheredBlocks {
    std::vector<double> values;
    std::vector<int> displacements;
};

GatheredBlocks gather_owned_blocks(const std::vector<double>& current,
                                  std::size_t width,
                                  const Strip& columns, const Strip& rows,
                                  std::size_t interior, const int dims[2],
                                  int rank, int size, MPI_Comm cart) {
    // The topology check guarantees interior >= 1.
    const auto int_limit = static_cast<std::size_t>(INT_MAX);
    if (interior > int_limit / interior)
        throw std::length_error("Packed block field exceeds MPI_Gatherv int limits");

    const std::size_t nx = columns.rows;
    const std::size_t ny = rows.rows;
    std::vector<double> send(nx * ny);
    for (std::size_t j = 1; j <= ny; ++j) {
        std::copy_n(current.data() + idx(1, j, width), nx,
                    send.data() + idx(0, j - 1, nx));
    }

    GatheredBlocks gathered;
    std::vector<int> counts;

    if (rank == 0) {
        counts.resize(size);
        gathered.displacements.resize(size);
        gathered.values.resize(interior * interior);

        std::size_t offset = 0;
        for (int source = 0; source < size; ++source) {
            int coords[2] = {};
            MPI_Cart_coords(cart, source, 2, coords);
            const Strip x = strip_for_rank(interior, coords[0], dims[0]);
            const Strip y = strip_for_rank(interior, coords[1], dims[1]);
            const std::size_t count = x.rows * y.rows;

            counts[source] = static_cast<int>(count);
            gathered.displacements[source] = static_cast<int>(offset);
            offset += count;
        }
    }

    MPI_Gatherv(send.data(), static_cast<int>(send.size()), MPI_DOUBLE,
                rank == 0 ? gathered.values.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? gathered.displacements.data() : nullptr,
                MPI_DOUBLE, 0, cart);

    return gathered;
}

std::vector<double> reconstruct_block_field(const Options& opt,
                                            const GatheredBlocks& gathered,
                                            const int dims[2], int size,
                                            MPI_Comm cart) {
    const std::size_t N = opt.N;
    const std::size_t width = N + 1;
    const std::size_t interior = N - 1;

    std::vector<double> field;
    if (width > field.max_size() / width)
        throw std::length_error("Global grid is too large");
    field.resize(width * width, 0.0);

    if (opt.case_id != 'V') {
        for (std::size_t k = 0; k < width; ++k) {
            field[idx(k, 0, width)] = 1.0;
            field[idx(k, N, width)] = 1.0;
            if (opt.case_id == '1') {
                field[idx(0, k, width)] = 1.0;
                field[idx(N, k, width)] = 1.0;
            }
        }
    }

    for (int source = 0; source < size; ++source) {
        int coords[2] = {};
        MPI_Cart_coords(cart, source, 2, coords);
        const Strip x = strip_for_rank(interior, coords[0], dims[0]);
        const Strip y = strip_for_rank(interior, coords[1], dims[1]);
        const double* block = gathered.values.data() + gathered.displacements[source];

        for (std::size_t j = 0; j < y.rows; ++j) {
            std::copy_n(block + idx(0, j, x.rows), x.rows,
                        field.data() + idx(x.first, y.first + j, width));
        }
    }

    return field;
}

// Phase 3: block heat solver with local halos and optional global output.
void solve_blocks(const Options& opt, int rank, int size) {
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);

    // Both dimensions must contain at least one interior node per partition.
    const std::size_t interior = opt.N - 1;
    if (interior < static_cast<std::size_t>(dims[0]) ||
        interior < static_cast<std::size_t>(dims[1])) {
        throw std::invalid_argument(
            "Empty blocks: each process-grid dimension must be <= N-1");
    }

    const double h = 1.0 / static_cast<double>(opt.N);
    const TimeGrid time = choose_time_grid(opt, h);

    // Dimension 0 = x (columns), dimension 1 = y (rows).
    const int periods[2] = {0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);

    int coords[2] = {};
    MPI_Cart_coords(cart, rank, 2, coords);

    const Strip columns = strip_for_rank(interior, coords[0], dims[0]);
    const Strip rows = strip_for_rank(interior, coords[1], dims[1]);
    const std::size_t nx = columns.rows;
    const std::size_t ny = rows.rows;
    const std::size_t x_last = columns.first + nx - 1;
    const std::size_t y_last = rows.first + ny - 1;

    int left, right, below, above;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &below, &above);

    if (opt.dump_block_topology) {
        const auto neighbor_label = [](int neighbor) {
            return neighbor == MPI_PROC_NULL ? std::string("null")
                                             : std::to_string(neighbor);
        };

        std::printf("rank=%d Px=%d Py=%d cx=%d cy=%d nx=%zu ny=%zu "
                    "x_first=%zu x_last=%zu y_first=%zu y_last=%zu "
                    "left=%s right=%s below=%s above=%s\n",
                    rank, dims[0], dims[1], coords[0], coords[1], nx, ny,
                    columns.first, x_last, rows.first, y_last,
                    neighbor_label(left).c_str(), neighbor_label(right).c_str(),
                    neighbor_label(below).c_str(), neighbor_label(above).c_str());
    }

    const std::size_t width = nx + 2;
    const std::size_t height = ny + 2;

    const auto mpi_int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (width > mpi_int_max || ny > mpi_int_max)
        throw std::length_error("Local block dimensions exceed MPI int limits");

    std::vector<double> current;
    if (height > current.max_size() / width)
        throw std::length_error("Local block is too large");

    current.assign(width * height, std::numeric_limits<double>::quiet_NaN());
    initialize_block(opt, columns, rows, width, current);
    std::vector<double> next = current;

    if (opt.dump_block_init) {
        dump_block_initial_field(current, "current", rank, columns, rows);
        dump_block_initial_field(next, "next", rank, columns, rows);
    }

    MPI_Datatype column_type = MPI_DATATYPE_NULL;
    MPI_Type_vector(static_cast<int>(ny), 1, static_cast<int>(width),
                    MPI_DOUBLE, &column_type);
    MPI_Type_commit(&column_type);

    if (opt.dump_block_init) {
        MPI_Count payload_bytes;
        MPI_Aint lower_bound, extent_bytes;
        MPI_Type_size_x(column_type, &payload_bytes);
        MPI_Type_get_extent(column_type, &lower_bound, &extent_bytes);

        std::printf("BLOCK_COLUMN rank=%d payload_bytes=%lld extent_bytes=%lld\n",
                    rank, static_cast<long long>(payload_bytes),
                    static_cast<long long>(extent_bytes));
    }

    if (!opt.check_block_halos.empty()) {
        std::vector<double> markers(current.size());
        for (std::size_t j = 0; j < height; ++j) {
            for (std::size_t i = 0; i < width; ++i) {
                markers[idx(i, j, width)] = expected_block_marker(
                    opt.N, columns, rows, i, j, false, false);
            }
        }

        const bool do_rows = opt.check_block_halos != "columns";
        const bool do_columns = opt.check_block_halos != "rows";

        if (do_rows)
            exchange_block_rows(markers, width, nx, ny, below, above, cart);
        if (do_columns)
            exchange_block_columns(markers, width, nx, left, right, column_type, cart);

        verify_block_markers(markers, opt.N, columns, rows,
                             width, height, do_rows, do_columns);

        std::printf("BLOCK_HALO rank=%d mode=%s status=PASS\n",
                    rank, opt.check_block_halos.c_str());
    }

    double elapsed = 0.0;
    double compute = 0.0;
    double communication = 0.0;

    if (time.steps > 0) {
        MPI_Barrier(cart);
        const double start = MPI_Wtime();

        for (int step = 0; step < time.steps; ++step) {
            const double begin_exchange = MPI_Wtime();
            exchange_block_rows(current, width, nx, ny, below, above, cart);
            exchange_block_columns(current, width, nx, left, right, column_type, cart);

            const double begin_compute = MPI_Wtime();
            update_owned_rows(current, next, width, ny, time.r_actual);
            current.swap(next);

            communication += begin_compute - begin_exchange;
            compute += MPI_Wtime() - begin_compute;
        }

        elapsed = MPI_Wtime() - start;
    }

    const double local_times[] = {elapsed, compute, communication};
    double max_times[3] = {};
    MPI_Reduce(local_times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, cart);

    std::vector<double> field;
    if (opt.output) {
        const GatheredBlocks gathered = gather_owned_blocks(
            current, width, columns, rows, interior, dims, rank, size, cart);
        if (rank == 0)
            field = reconstruct_block_field(opt, gathered, dims, size, cart);
    }

    double max_error = 0.0;
    double sum_squared_error = 0.0;
    if (opt.case_id == 'V') {
        double local_max = 0.0;
        double local_sum = 0.0;

        for (std::size_t j = 1; j <= ny; ++j) {
            const std::size_t global_j = rows.first + j - 1;
            for (std::size_t i = 1; i <= nx; ++i) {
                const std::size_t global_i = columns.first + i - 1;
                const double exact = exact_v(global_i * h, global_j * h, time.final_time);
                const double error = current[idx(i, j, width)] - exact;
                local_max = std::max(local_max, std::abs(error));
                local_sum += error * error;
            }
        }

        MPI_Reduce(&local_max, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
        MPI_Reduce(&local_sum, &sum_squared_error, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    }

    MPI_Type_free(&column_type);
    MPI_Comm_free(&cart);

    if (rank == 0) {
        if (opt.output)
            write_field(*opt.output, field);

        print_run_summary(opt, time, size, max_times[0], max_times[1], max_times[2]);

        if (opt.case_id == 'V') {
            std::cout << " err_inf=" << max_error
                      << " err_l2_h=" << std::sqrt(h * h * sum_squared_error);
        }
        std::cout << '\n';
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int status = 0;
    try {
        const Options opt = parse_options(argc, argv);
        if (opt.decomp == "serial") {
            if (rank == 0)
                solve_serial(opt);
        } else {
            try {
                if (opt.decomp == "blocks")
                    solve_blocks(opt, rank, size);
                else
                    solve_strips(opt, rank, size);
            } catch (const std::exception& error) {
                if (size == 1) throw;
                std::fprintf(stderr, "rank=%d: %s\n", rank, error.what());
                MPI_Abort(MPI_COMM_WORLD, 1);
                return 1;
            }
        }
    } catch (const std::exception& error) {
        if (rank == 0)
            std::cerr << error.what() << '\n';
        status = 1;
    }

    MPI_Finalize();
    return status;
}
