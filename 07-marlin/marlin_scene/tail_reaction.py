def tail_reaction(sweep, slope,
                  advance):
    inflow = advance * slope
    push = sweep**2
    loss = inflow**2
    return .75 * (push - loss)
