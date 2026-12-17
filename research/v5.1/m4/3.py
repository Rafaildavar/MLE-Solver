def solve(train, query):
    x = np.asarray(train, dtype=float)
    p = query['period']
    h = query['horizon']
    hours = np.arange(h)
    profile = x[-p:][hours % p]
    delta = 0.0
    shift = delta * np.exp(-(hours + 1) / p)
    return (profile + shift).tolist()
