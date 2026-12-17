def solve(train, query):
    x = np.asarray(train, dtype=float)
    p = query['period']
    h = query['horizon']
    hours = np.arange(h)
    profile = x[-p:][hours % p]
    delta = np.median(x[-6:] - x[-p-6:-p])
    shift = delta * np.exp(-(hours + 1) / p)
    return (profile + 0.1 * shift).tolist()
