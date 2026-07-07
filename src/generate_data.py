import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_PLAYERS = 5000

POSITIONS = ["ST", "CF", "LW", "RW", "CAM", "CM", "CDM", "LB", "RB", "CB", "GK"]
POSITION_WEIGHTS = [0.09, 0.05, 0.07, 0.07, 0.08, 0.12, 0.10, 0.08, 0.08, 0.16, 0.10]

NATIONALITIES = [
    "England", "Spain", "Brazil", "Argentina", "France", "Germany", "Italy",
    "Portugal", "Netherlands", "Belgium", "India", "USA", "Japan", "Croatia",
    "Uruguay", "Colombia", "Nigeria", "Senegal", "Morocco", "South Korea"
]

CLUBS = [
    "Real Madrid", "Man City", "Bayern Munich", "PSG", "Liverpool", "Barcelona",
    "Chelsea", "Arsenal", "Inter Milan", "Juventus", "Dortmund", "Atletico Madrid",
    "Napoli", "Man United", "Tottenham", "AC Milan", "Newcastle", "Sevilla",
    "Ajax", "Porto"
]


def sample_age():
    # Skewed towards prime career years 20-29
    return int(np.clip(np.random.normal(25, 4.2), 16, 40))


def position_profile(position):
    """
    Returns base means for (pace, shooting, passing, dribbling, defending, physical)
    depending on position, so a CB naturally has high defending/physical and low
    shooting, a ST has high shooting/pace and low defending, etc.
    """
    profiles = {
        "ST":  (78, 75, 60, 74, 30, 70),
        "CF":  (75, 72, 68, 76, 32, 68),
        "LW":  (82, 68, 65, 78, 30, 62),
        "RW":  (82, 68, 65, 78, 30, 62),
        "CAM": (72, 65, 74, 78, 38, 60),
        "CM":  (68, 55, 72, 70, 55, 68),
        "CDM": (62, 45, 68, 62, 72, 74),
        "LB":  (72, 40, 62, 66, 68, 68),
        "RB":  (72, 40, 62, 66, 68, 68),
        "CB":  (55, 30, 50, 48, 80, 78),
        "GK":  (40, 20, 40, 35, 20, 60),  # GK uses separate "diving/handling" in real data
    }
    return profiles[position]


def sample_attributes(position, age):
    pace_m, shot_m, pass_m, drib_m, def_m, phys_m = position_profile(position)

    # Age curve: attributes rise until ~27 then decline slightly, pace declines faster
    age_factor = -0.15 * (age - 27) ** 2 / 10
    pace_age_penalty = -0.05 * max(0, age - 29) * 2

    def draw(mean, extra_penalty=0):
        val = np.random.normal(mean + age_factor + extra_penalty, 7)
        return int(np.clip(val, 20, 99))

    pace = draw(pace_m, pace_age_penalty)
    shooting = draw(shot_m)
    passing = draw(pass_m)
    dribbling = draw(drib_m)
    defending = draw(def_m)
    physical = draw(phys_m)

    return pace, shooting, passing, dribbling, defending, physical


def compute_overall(position, age, pace, shooting, passing, dribbling, defending, physical):
    """
    Weighted combination mimicking how FIFA/FC computes 'Overall' per position,
    plus age-based potential ceiling and a bit of random scouting noise.
    """
    weights = {
        "ST":  (0.20, 0.30, 0.10, 0.20, 0.05, 0.15),
        "CF":  (0.18, 0.25, 0.15, 0.22, 0.05, 0.15),
        "LW":  (0.25, 0.20, 0.15, 0.25, 0.05, 0.10),
        "RW":  (0.25, 0.20, 0.15, 0.25, 0.05, 0.10),
        "CAM": (0.15, 0.18, 0.25, 0.25, 0.07, 0.10),
        "CM":  (0.12, 0.12, 0.28, 0.20, 0.13, 0.15),
        "CDM": (0.08, 0.07, 0.20, 0.12, 0.33, 0.20),
        "LB":  (0.18, 0.05, 0.20, 0.15, 0.27, 0.15),
        "RB":  (0.18, 0.05, 0.20, 0.15, 0.27, 0.15),
        "CB":  (0.05, 0.03, 0.12, 0.08, 0.42, 0.30),
        "GK":  (0.05, 0.02, 0.10, 0.05, 0.08, 0.70),
    }
    w = weights[position]
    raw = (w[0]*pace + w[1]*shooting + w[2]*passing +
           w[3]*dribbling + w[4]*defending + w[5]*physical)

    noise = np.random.normal(0, 2.5)
    overall = raw + noise
    return int(np.clip(overall, 40, 99))


def compute_potential(overall, age):
    if age <= 21:
        bump = np.random.uniform(5, 15)
    elif age <= 25:
        bump = np.random.uniform(2, 8)
    elif age <= 30:
        bump = np.random.uniform(0, 3)
    else:
        bump = 0
    return int(np.clip(overall + bump, overall, 99))


def compute_value_eur(overall, potential, age):
    base = (overall ** 3) * 20
    potential_mult = 1 + (potential - overall) * 0.03
    age_mult = 1.4 if age <= 23 else (1.0 if age <= 29 else 0.5)
    noise_mult = np.random.uniform(0.85, 1.15)
    value = base * potential_mult * age_mult * noise_mult
    return int(max(10000, value))


def compute_wage_eur(overall, value_eur):
    wage = (value_eur / 1000) * np.random.uniform(0.8, 1.2)
    return int(max(500, wage))


def generate_dataset(n=N_PLAYERS):
    rows = []
    for i in range(n):
        position = np.random.choice(POSITIONS, p=POSITION_WEIGHTS)
        age = sample_age()
        pace, shooting, passing, dribbling, defending, physical = sample_attributes(position, age)
        overall = compute_overall(position, age, pace, shooting, passing, dribbling, defending, physical)
        potential = compute_potential(overall, age)
        value_eur = compute_value_eur(overall, potential, age)
        wage_eur = compute_wage_eur(overall, value_eur)

        rows.append({
            "player_id": i + 1,
            "name": f"Player_{i+1}",
            "age": age,
            "nationality": np.random.choice(NATIONALITIES),
            "club": np.random.choice(CLUBS),
            "position": position,
            "preferred_foot": np.random.choice(["Left", "Right"], p=[0.25, 0.75]),
            "pace": pace,
            "shooting": shooting,
            "passing": passing,
            "dribbling": dribbling,
            "defending": defending,
            "physical": physical,
            "potential": potential,
            "value_eur": value_eur,
            "wage_eur": wage_eur,
            "overall": overall,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_dataset()
    os.makedirs("data/raw", exist_ok=True)
    out_path = "data/raw/fifa_players.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} players -> {out_path}")
    print(df.head())
