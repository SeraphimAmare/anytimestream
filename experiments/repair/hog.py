"""Interference: another process reads the same disk in bursts of 1 to 5 seconds."""
import mmap, os, random, sys, time
CH = 8 << 20
fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECT)
b, n, r = mmap.mmap(-1, CH), os.path.getsize(sys.argv[1]) // CH, random.Random(0)
while True:
    t = time.time() + r.uniform(1, 5)
    while time.time() < t:
        os.preadv(fd, [b], r.randrange(n) * CH)
    time.sleep(r.uniform(1, 5))
