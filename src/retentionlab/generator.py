"""Seeded synthetic event generator.

The data is deliberately synthetic and labeled as such everywhere it is
shown. It mimics the *shape* of product event data — weekly signup cohorts,
activation, retention decay, purchases, and an A/B experiment with a real
(planted) effect — so the analytics downstream can be exercised and tested
honestly. No number produced from this data describes a real business.

The raw stream intentionally contains ~1% duplicate events and is shuffled
out of chronological order, because real event pipelines deliver both.
Ingestion (see ingestion.py) is responsible for cleaning that up.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

EVENT_TYPES = ("signup", "activate", "session", "purchase")


@dataclass
class GeneratedData:
    events: list[dict] = field(default_factory=list)
    users: int = 0
    seed: int = 42
    synthetic: bool = True


def _event(rng: random.Random, user_id: str, event_type: str, when: datetime,
           variant: str, amount_cents: int | None = None,
           session_id: str | None = None) -> dict:
    # Arrival delay: most events land within the hour; ~2% arrive 3-5 days
    # late (offline clients, retries) and should be flagged at ingestion.
    if rng.random() < 0.02:
        delay = timedelta(days=rng.uniform(3, 5))
    else:
        delay = timedelta(minutes=rng.uniform(0, 60))
    return {
        "event_id": uuid.UUID(int=rng.getrandbits(128)).hex,
        "user_id": user_id,
        "event_type": event_type,
        "occurred_at": when.isoformat(),
        "ingested_at": (when + delay).isoformat(),
        "session_id": session_id,
        "amount_cents": amount_cents,
        "variant": variant,
    }


def generate(users: int = 4000, weeks: int = 12, seed: int = 42,
             start: datetime | None = None,
             duplicate_rate: float = 0.01) -> GeneratedData:
    """Generate a synthetic event stream.

    Behaviour model (all parameters are assumptions, stated plainly):
    - Signups spread over `weeks` weeks, growing ~6% week over week.
    - Each user is randomised 50/50 into experiment variant A or B.
    - Activation probability: 62% for A, 68% for B (the planted effect the
      A/B module should detect at this sample size).
    - Activated users return with daily probability that decays with age:
      p(day) = base * exp(-day / 21), base drawn per user (0.15–0.75), so
      cohorts show realistic retention decay with a loyal tail.
    - Active users purchase on ~4% of session days (7% for the loyal tail),
      basket $5–$60.
    """
    rng = random.Random(seed)
    start = start or datetime(2026, 9, 7, tzinfo=timezone.utc)  # a Monday
    horizon = start + timedelta(weeks=weeks)

    # Weekly signup weights with growth, normalised to `users`.
    weights = [1.06 ** w for w in range(weeks)]
    total_w = sum(weights)
    weekly_counts = [round(users * w / total_w) for w in weights]

    events: list[dict] = []
    user_seq = 0
    for week, count in enumerate(weekly_counts):
        for _ in range(count):
            user_seq += 1
            user_id = f"user_{user_seq:05d}"
            variant = "B" if rng.random() < 0.5 else "A"
            signup = start + timedelta(
                days=week * 7 + rng.randrange(7),
                hours=rng.randrange(24), minutes=rng.randrange(60))
            if signup >= horizon:
                signup = horizon - timedelta(hours=1)
            events.append(_event(rng, user_id, "signup", signup, variant))

            activation_p = 0.68 if variant == "B" else 0.62
            if rng.random() >= activation_p:
                continue
            activated = signup + timedelta(hours=rng.expovariate(1 / 6))
            if activated >= horizon:
                continue
            events.append(_event(rng, user_id, "activate", activated, variant))

            base = rng.uniform(0.15, 0.75)
            loyal = base > 0.55
            day = activated
            while day < horizon:
                age_days = (day - signup).days
                p_active = base * pow(2.718281828, -age_days / 21)
                if rng.random() < p_active:
                    session_id = uuid.UUID(int=rng.getrandbits(128)).hex[:12]
                    when = day + timedelta(hours=rng.randrange(24))
                    events.append(_event(rng, user_id, "session", when,
                                         variant, session_id=session_id))
                    purchase_p = 0.07 if loyal else 0.04
                    if rng.random() < purchase_p:
                        amount = rng.randrange(500, 6001)
                        events.append(_event(
                            rng, user_id, "purchase",
                            when + timedelta(minutes=rng.randrange(5, 90)),
                            variant, amount_cents=amount,
                            session_id=session_id))
                day += timedelta(days=1)

    # Real pipelines redeliver: inject duplicates, then shuffle so arrival
    # order is not event order.
    duplicates = [dict(e) for e in events if rng.random() < duplicate_rate]
    events.extend(duplicates)
    rng.shuffle(events)
    return GeneratedData(events=events, users=user_seq, seed=seed)
