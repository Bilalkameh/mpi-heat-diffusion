Serial solver sanity checks

check1.bin
Command:
./heat --case 1 --N 2 --steps 2 --r 0.2 --out check1.bin
Expected center: 0.96
Observed center: 0.96

check2.bin
Command:
./heat --case 2 --N 2 --steps 2 --r 0.2 --out check2.bin
Expected center: 0.48
Observed center: 0.48

checkV.bin
Command:
./heat --case V --N 2 --r 0.2 --T 0.08 --out checkV.bin
Expected:
steps=2
r_actual=0.16
dt=0.04
T=0.08
center=0.1296
Observed: all matched

test.bin
Command:
./heat --case 2 --N 4 --steps 2 --out test.bin
Expected size:
(4+1)^2 * 8 = 200 bytes
Observed: 200 bytes

Stability rejection:
./heat --case 2 --N 2 --steps 1 --r 0.26
Observed:
r=0.26 must satisfy 0 < r <= 0.25 for the 2D explicit scheme
