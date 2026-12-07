def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
    if b == 0:
        raise ValueError("division by zero")
    return a / b

def square(x):
    return x * x

def cube(x):
    return x * x * x

def is_even(n):
    return n % 2 == 0

def is_odd(n):
    return n % 2 == 1

def maximum(a, b):
    if a > b:
        return a
    return b

def minimum(a, b):
    if a < b:
        return a
    return b

def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result = result * i
    return result

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

def sum_list(xs):
    total = 0
    for x in xs:
        total = total + x
    return total

def mean(xs):
    if len(xs) == 0:
        return 0.0
    return sum_list(xs) / len(xs)

def reverse_list(xs):
    out = []
    for i in range(len(xs) - 1, -1, -1):
        out.append(xs[i])
    return out

def contains(xs, v):
    for x in xs:
        if x == v:
            return True
    return False

def count_vowels(s):
    count = 0
    for ch in s.lower():
        if ch in "aeiou":
            count = count + 1
    return count

def relu(x):
    if x > 0:
        return x
    return 0

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

def matmul(A, B):
    cols = list(zip(*B))
    return [[dot(row, c) for c in cols] for row in A]

def transpose(A):
    return [list(col) for col in zip(*A)]

def bubble_sort(xs):
    arr = list(xs)
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

def binary_search(xs, v):
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == v:
            return mid
        if xs[mid] < v:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

def merge_sort(xs):
    if len(xs) <= 1:
        return xs
    mid = len(xs) // 2
    left = merge_sort(xs[:mid])
    right = merge_sort(xs[mid:])
    out = []
    i, j = 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i = i + 1
        else:
            out.append(right[j])
            j = j + 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out

def quicksort(xs):
    if len(xs) <= 1:
        return xs
    pivot = xs[0]
    less = [x for x in xs[1:] if x <= pivot]
    more = [x for x in xs[1:] if x > pivot]
    return quicksort(less) + [pivot] + quicksort(more)

def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a

def lcm(a, b):
    return a * b // gcd(a, b)

def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i = i + 1
    return True

def primes_upto(n):
    out = []
    for x in range(2, n + 1):
        if is_prime(x):
            out.append(x)
    return out

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_file(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def load_json(path):
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, obj):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
