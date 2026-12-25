"""Replay MM-AQA and CSC from their recorded decisions, votes and blinded grades."""
import math

ALPHAS = (.05, .10, .15, .20, .30, .40, .50)


def conformal_thresholds(scores):
    scores = sorted(scores)
    return {f"a{alpha:.2f}": scores[math.ceil((len(scores) + 1) * (1 - alpha)) - 1]
            for alpha in ALPHAS}


def mmaqa_outcomes(record):
    for configuration, steps in record["configurations"].items():
        caps = (1, 2, 3) if configuration.startswith("iterative") else (1,)
        for cap in caps:
            history = steps[:cap]
            final = history[-1]
            calls = sum(step["calls"] for step in history)
            for threshold in range(5):
                correct = None
                if final["decision"] is None or final["confidence"] is None:
                    terminal = "technical"
                elif (final["decision"] != "APPROVE" or final["confidence"] <= threshold
                      or final["abstained"]):
                    terminal = "mark"
                else:
                    terminal, correct = final["grade"]
                yield f"{configuration}_R{cap}_t{threshold}", dict(
                    terminal=terminal, correct=correct, calls=calls,
                    qualified_idk=terminal == "no_candidate" and final["qualified_idk"])


def csc_outcomes(record, thresholds):
    options = record["options"]
    probabilities = [math.fsum(option["member_mass"]) / 3 for option in options]
    for setting in (*thresholds, "consensus"):
        if setting == "consensus":
            prediction = [i for i, option in enumerate(options) if option["votes"] >= 2]
        else:
            prediction = [i for i, prob in enumerate(probabilities) if 1 - prob <= thresholds[setting]]
        correct = None
        if record["failed"]:
            terminal = "technical"
        elif len(prediction) != 1:
            terminal = "withhold"
        elif options[prediction[0]]["unanswerable"]:
            terminal = "mark"
        else:
            terminal, correct = options[prediction[0]]["grade"]
        yield setting, dict(terminal=terminal, correct=correct, calls=record["calls"])
