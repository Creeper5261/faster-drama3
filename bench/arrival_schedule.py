"""Reproducible arrival times for independent loopback clients."""
import random


def arrivals(light=False, varied=False):
    """Independent renewal clocks followed by a staggered rush and a quiet tail."""
    events = []
    for user in range(12):
        rng = random.Random(7100+user)
        primary = f"user{user}"
        secondary = "abc"[user%3]+str(user)
        if light:
            events.append((rng.uniform(0, 6), user, primary))
            events.append((rng.uniform(6, 14), user, secondary))
            continue
        if varied:
            primary = f"mix{user}"
        t = rng.uniform(0, 3)
        for key in (primary, secondary, primary):
            events.append((t, user, key))
            t += rng.expovariate(1.0)
        events.append((6+rng.uniform(0, .32), user, primary))
        events.append((7+rng.uniform(0, 5), user, secondary))
    if not light:
        events.extend([(.4, 12, "story"), (5.8, 13, "story")])
    return sorted(events)
