import os
import sys
from math import gcd, isqrt

# Divisor Sum Sprint: sigma(X) for up to 128 integers X < 2^62.
# Strategy: batched-gcd trial division by the primes below 1000, exact
# square roots, deterministic Miller-Rabin for < 2^64, a short Pollard-Brent
# budget for medium factors, then Montgomery-curve ECM (stage 1) run for
# several numbers at once through one CRT-packed modulus, with a full
# Pollard-Brent fallback so every composite is eventually split.


def _trial_chunks():
    # Primes below 1000 grouped into chunks whose product is ~2^170, so one
    # gcd per chunk tells whether any prime of the chunk divides n.
    bs = bytearray(b"\x01") * 1000
    bs[0:2] = b"\x00\x00"
    for i in range(2, 32):
        if bs[i]:
            bs[i * i:1000:i] = b"\x00" * len(range(i * i, 1000, i))
    chunks = []
    prod = 1
    cur = []
    for p in range(2, 1000):
        if bs[p]:
            if prod > 1 << 170:
                chunks.append((prod, cur))
                prod = 1
                cur = []
            prod *= p
            cur.append(p)
    chunks.append((prod, cur))
    return chunks


CHUNKS = _trial_chunks()


def _ecm_prime_powers(bound):
    # Prime powers q <= bound (the stage-1 scalar factors), each with the
    # bit string the Montgomery ladder walks.
    bs = bytearray(b"\x01") * (bound + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, int(bound ** 0.5) + 1):
        if bs[i]:
            bs[i * i:bound + 1:i] = b"\x00" * len(range(i * i, bound + 1, i))
    out = []
    for p in range(2, bound + 1):
        if bs[p]:
            q = p
            while q * p <= bound:
                q *= p
            out.append(bin(q)[3:])
    return out


ECM_PP = _ecm_prime_powers(400)
POLLARD_BUDGET = 1500
ECM_CURVES = 40
ECM_GROUP = 3


def is_prime(n):
    # Deterministic for n < 2^64: the seven-base set; three bases below
    # 4,759,123,141.
    if n < 4759123141:
        bases = (2, 7, 61)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n, budget, attempt):
    # Brent cycle search, gcd batched every 256 steps. Returns a proper
    # factor, or None when the step budget runs out / the cycle closes.
    c = 17 + 2 * attempt
    y = 2 + attempt
    r = 1
    q = 1
    steps = 0
    while steps < budget:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        steps += r
        k = 0
        while k < r:
            ys = y
            batch = r - k
            if batch > 256:
                batch = 256
            for i in range(batch):
                y = (y * y + c) % n
                q = q * (x - y)
                if (i + 1) % 4 == 0:
                    q %= n
            q %= n
            steps += batch
            g = gcd(q, n)
            q = 1
            k += batch
            if g > 1:
                if g < n:
                    return g
                yy = ys
                for _ in range(batch):
                    yy = (yy * yy + c) % n
                    gg = gcd(x - yy, n)
                    if gg > 1:
                        return gg if gg < n else None
                return None
            if steps >= budget:
                return None
        r = int(r * 2.5) + 1
    return None


def ecm_packed(group, sigma):
    # One Montgomery ECM stage-1 curve for every n in group at once: all
    # arithmetic is modulo M = product of the group (pairwise coprime), so
    # each packed operation advances every number's curve simultaneously.
    # Returns {n: proper factor} for the numbers this curve splits.
    M = 1
    for n in group:
        M *= n
    u = (sigma * sigma - 5) % M
    v = (4 * sigma) % M
    x = pow(u, 3, M)
    z = pow(v, 3, M)
    try:
        inv = pow((16 * x * v) % M, -1, M)
    except ValueError:
        return {n: g for n in group if 1 < (g := gcd(u, n)) < n}
    a24 = (pow(v - u, 3, M) * (3 * u + v) % M) * inv % M
    res = {}
    for bits in ECM_PP:
        x0, z0 = x, z
        a = x0 + z0
        aa = a * a % M
        b = x0 - z0
        bb = b * b % M
        cc = aa - bb
        x1 = aa * bb % M
        z1 = cc * (bb + a24 * cc) % M
        for bit in bits:
            if bit == "0":
                a = x0 + z0
                b = x0 - z0
                c_ = x1 + z1
                d = x1 - z1
                da = d * a % M
                cb = c_ * b % M
                s = da + cb
                df = da - cb
                x1 = z * s * s % M
                z1 = x * df * df % M
                a = x0 + z0
                aa = a * a % M
                b = x0 - z0
                bb = b * b % M
                cc = aa - bb
                x0 = aa * bb % M
                z0 = cc * (bb + a24 * cc) % M
            else:
                a = x0 + z0
                b = x0 - z0
                c_ = x1 + z1
                d = x1 - z1
                da = d * a % M
                cb = c_ * b % M
                s = da + cb
                df = da - cb
                x0 = z * s * s % M
                z0 = x * df * df % M
                a = x1 + z1
                aa = a * a % M
                b = x1 - z1
                bb = b * b % M
                cc = aa - bb
                x1 = aa * bb % M
                z1 = cc * (bb + a24 * cc) % M
        x, z = x0, z0
        for n in group:
            if n not in res:
                g = gcd(z, n)
                if 1 < g < n:
                    res[n] = g
        if len(res) == len(group):
            break
    return res


def factor_all(xs):
    # Returns a list of {prime: exponent} dicts, one per distinct input.
    facs = [dict() for _ in xs]
    hard = {}  # composite leftover -> [(index, exponent multiplier)]

    def process(i, n, mult):
        # n has no prime factor below 1000.
        while n > 1:
            r = isqrt(n)
            if r * r == n:
                n = r
                mult *= 2
                continue
            if n < 1018081 or is_prime(n):
                facs[i][n] = facs[i].get(n, 0) + mult
                return
            hard.setdefault(n, []).append((i, mult))
            return

    for i, X in enumerate(xs):
        n = X
        fac = facs[i]
        for prod, primes in CHUNKS:
            if n == 1:
                break
            if gcd(n, prod) > 1:
                for p in primes:
                    if n % p == 0:
                        e = 0
                        while n % p == 0:
                            n //= p
                            e += 1
                        fac[p] = e
                        if n == 1:
                            break
            if n <= primes[-1] * primes[-1]:
                break
        if n > 1:
            process(i, n, 1)

    attempt = 0
    while hard:
        items = sorted(hard.items(), key=lambda kv: -kv[0])
        hard = {}
        deferred = []
        # First a short Pollard budget per number: medium factors are
        # cheaper this way than with ECM curves.
        for n, where in items:
            g = pollard_brent(n, POLLARD_BUDGET, attempt)
            if g is None:
                deferred.append((n, where))
            else:
                for i, mult in where:
                    process(i, g, mult)
                    process(i, n // g, mult)
        # ECM on the rest: one curve per round for each coprime group of
        # up to ECM_GROUP numbers, regrouping every round so groups stay
        # full as numbers split off.
        pool = deferred
        for round_no in range(ECM_CURVES):
            if not pool:
                break
            if len(pool) == 1 and round_no >= 10:
                break
            if len(pool) == 2 and round_no >= 25:
                break
            groups = []
            leftover = []
            for n, where in pool:
                placed = False
                for grp in groups:
                    if len(grp) >= ECM_GROUP:
                        continue
                    prod = 1
                    for m, _ in grp:
                        prod *= m
                    g = gcd(n, prod)
                    if g == 1:
                        grp.append((n, where))
                        placed = True
                        break
                    if g < n:
                        for i, mult in where:
                            process(i, g, mult)
                            process(i, n // g, mult)
                        placed = True
                        break
                if not placed:
                    if len(groups) < (len(pool) + ECM_GROUP - 1) // ECM_GROUP:
                        groups.append([(n, where)])
                    else:
                        leftover.append((n, where))
            pool = leftover
            for grp in groups:
                res = ecm_packed([n for n, _ in grp], 6 + round_no)
                for n, where in grp:
                    g = res.get(n)
                    if g is None:
                        pool.append((n, where))
                    else:
                        for i, mult in where:
                            process(i, g, mult)
                            process(i, n // g, mult)
        # Fallback: full Pollard-Brent, fresh constants until it splits.
        for n, where in pool:
            att = attempt
            g = None
            while g is None:
                att += 1
                g = pollard_brent(n, 1 << 62, att)
            for i, mult in where:
                process(i, g, mult)
                process(i, n // g, mult)
        attempt += 1
    return facs


def sigma_of(fac):
    total = 1
    for p, e in fac.items():
        if e == 1:
            total *= p + 1
        else:
            total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read().split()
        out_path = os.path.join(out_dir, name.rsplit(".", 1)[0] + ".out")
    else:
        data = sys.stdin.buffer.read().split()
        out_path = None
    nums = list(map(int, data))
    xs = nums[1:1 + nums[0]] if nums else []
    distinct = list(dict.fromkeys(xs))
    facs = factor_all(distinct)
    sigma = {x: sigma_of(f) for x, f in zip(distinct, facs)}
    out = "\n".join(str(sigma[x]) for x in xs)
    if out:
        out += "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
