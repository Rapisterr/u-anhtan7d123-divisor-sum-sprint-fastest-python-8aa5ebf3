"""Sum of divisors sigma(X) for up to 128 integers below 2^62.

Reads /input/<id>.in (N, then N integers), writes /output/<id>.out
with one sigma(X) per line.  Factorisation: prime factors below 1000
are stripped with one gcd against their primorial, perfect squares are
split with isqrt, primality is decided by the Baillie-PSW test (a
strong Miller-Rabin test to base 2 plus a strong Lucas test, verified
to decide every integer below 2^64), and remaining composites are
split with Pollard's rho in Brent's form with batched gcds and
fallback constants.
"""

from math import gcd, isqrt
from os import listdir


def _primes_below(limit):
    sieve = bytearray(b"\x01") * limit
    sieve[0] = sieve[1] = 0
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    return [i for i in range(limit) if sieve[i]]


# Primes below 1000 and their product (the primorial).  One gcd against
# the primorial reveals every prime factor below 1000 at once, which
# is far cheaper than trial-dividing by each of them.
SMALL_PRIMES = _primes_below(1000)
PRIMORIAL = 1
for _p in SMALL_PRIMES:
    PRIMORIAL *= _p


def _jacobi(a, n):
    """Jacobi symbol (a / n) for odd positive n."""
    a %= n
    t = 1
    while a:
        while a % 2 == 0:
            a //= 2
            r = n % 8
            if r == 3 or r == 5:
                t = -t
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def _strong_lucas(n):
    """Strong Lucas probable-prime test with Selfridge parameters:
    D = 5, -7, 9, -11, ... the first with Jacobi(D, n) = -1,
    P = 1, Q = (1 - D) / 4."""
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0:
            return abs(D) == n
        D = -(D + 2) if D > 0 else -(D - 2)
    Q = (1 - D) // 4
    d = n + 1
    s = (d & -d).bit_length() - 1
    d >>= s
    # Binary method: build U_d, V_d and Q^d from the top bit down,
    # starting from U_1 = 1, V_1 = P = 1.
    U, V, Qk = 1, 1, Q
    for bit in bin(d)[3:]:
        # Double the index: U_2k = U_k V_k, V_2k = V_k^2 - 2 Q^k.
        U = U * V % n
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            # Advance one step: U' = (U + V) / 2, V' = (D U + V) / 2,
            # halving modulo the odd n.
            U, V = U + V, D * U + V
            if U % 2:
                U += n
            if V % 2:
                V += n
            U = (U // 2) % n
            V = (V // 2) % n
            Qk = Qk * Q % n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def is_prime(n):
    """Primality of an odd n with no prime factor below 1000 (or a
    small leftover from a square root / rho split)."""
    if n < 4294967296:
        # Deterministic Miller-Rabin bases below 2^32 (and the first
        # two alone below 1,373,653).
        bases = (2, 3) if n < 1373653 else (2, 7, 61)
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
    # Baillie-PSW: strong Miller-Rabin to base 2, then strong Lucas.
    # No counterexample exists below 2^64 (verified exhaustively), so
    # this decides every n in range, strong pseudoprimes to small
    # bases and Carmichael numbers included.
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x != 1 and x != n - 1:
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return _strong_lucas(n)


def pollard_brent(n):
    """Return a nontrivial factor of the odd composite n.

    Brent's cycle search; the differences x - y are accumulated into
    one product (reduced every eight steps) and a gcd is taken per
    block of 256 steps, so gcd runs rarely.  The first constant is 3,
    not 1, so numbers crafted to make x^2 + 1 from 2 close without a
    factor still split; if a constant ever does close without
    splitting n, the next one is tried.
    """
    for c in (3, 1, 2, 5, 7, 11, 13, 17):
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                block = r - k
                if block > 256:
                    block = 256
                done = 0
                while done + 8 <= block:
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    q %= n
                    done += 8
                while done < block:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    done += 1
                g = gcd(q, n)
                k += block
            r <<= 1
        if g == n:
            # The block overshot: replay it one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
    raise ArithmeticError("pollard rho failed")  # unreachable in practice


def sigma(n):
    """Sum of all positive divisors of n, 2 <= n < 2^62."""
    factors = []

    # Strip prime factors below 1000 with a single gcd.  The gcd g is
    # squarefree; walk the small primes only until p^2 > g, past
    # which whatever remains of g is itself prime.
    g = gcd(n, PRIMORIAL)
    if g > 1:
        for p in SMALL_PRIMES:
            if p * p > g:
                p = g
            if g % p == 0:
                while n % p == 0:
                    n //= p
                    factors.append(p)
                g //= p
                if g == 1:
                    break

    # Split what is left.  Squares first (isqrt is cheap and the
    # square of a large prime would make rho walk ~sqrt(p) steps),
    # then primality, then rho.
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
        elif is_prime(m):
            factors.append(m)
        else:
            d = pollard_brent(m)
            stack.append(d)
            stack.append(m // d)

    # sigma is multiplicative: for p^e the factor is (p^(e+1)-1)/(p-1).
    factors.sort()
    result = 1
    i = 0
    end = len(factors)
    while i < end:
        p = factors[i]
        e = 1
        i += 1
        while i < end and factors[i] == p:
            e += 1
            i += 1
        result *= (p ** (e + 1) - 1) // (p - 1)
    return result


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        numbers = list(map(int, f.read().split()))
    cache = {}
    out = []
    for x in numbers[1:]:
        s = cache.get(x)
        if s is None:
            s = sigma(x)
            cache[x] = s
        out.append(str(s))
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
