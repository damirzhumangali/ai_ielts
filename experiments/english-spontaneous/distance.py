def error(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nr = [i]
        for j, y in enumerate(b, 1):
            nr.append(min(nr[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nr
    return row[-1]
