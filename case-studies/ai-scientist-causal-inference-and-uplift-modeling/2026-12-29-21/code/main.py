# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Causal Uplift Modeling (T-Learner Approach)
Aegis HealthTech AI Scientist Interview Case Study

This script simulates historical wellness nudge data, trains separate
base regressors for control (no nudge) and treatment (nudge), computes
Individual Treatment Effects (ITE), and demonstrates policy decision
rules to maximize retention and suppress "sleeping dogs".
"""

import random

# Fix random seed for reproducibility
random.seed(42)

def generate_synthetic_data(n_samples=200):
    """Generates synthetic employee wellness data with known causal effects."""
    data = []
    for _ in range(n_samples):
        # Features: [Stress Score (0-1), Tenure (Years), Prior Engagement (0-1)]
        stress = round(random.random(), 2)
        tenure = round(random.uniform(0.1, 5.0), 2)
        engagement = round(random.random(), 2)
        
        # Treatment assignment (50% treated via historical exploration)
        treatment = random.choice([0, 1])
        
        # True Data Generating Process for Retention Probability Y
        # Base retention influenced by tenure and engagement
        base_retention = 0.4 + 0.1 * tenure + 0.2 * engagement
        
        # Heterogeneous Treatment Effect (HTE):
        # - High stress + high engagement = Persuadable (positive lift)
        # - High stress + low engagement = Sleeping Dog (negative lift)
        # - Low stress = Sure Thing / Unaffected (zero lift)
        if stress > 0.6 and engagement > 0.5:
            true_lift = 0.25 # Persuadable
        elif stress > 0.6 and engagement <= 0.5:
            true_lift = -0.15 # Sleeping dog (fatigue)
        else:
            true_lift = 0.00 # Sure thing / no effect
            
        # Outcome Y under assigned treatment
        prob_y = base_retention + (treatment * true_lift)
        prob_y = max(0.0, min(1.0, prob_y))
        outcome = 1 if random.random() < prob_y else 0
        
        data.append({
            "stress": stress,
            "tenure": tenure,
            "engagement": engagement,
            "treatment": treatment,
            "outcome": outcome,
            "true_lift": true_lift
        })
    return data

class SimpleLinearRegressor:
    """A minimal linear regressor using normal equations / simple heuristics for demonstration."""
    def __init__(self):
        self.weights = [0.0, 0.0, 0.0]
        self.bias = 0.5

    def fit(self, X, y):
        # Simplified gradient descent mock fit for standard library demo
        lr = 0.05
        for _ in range(100):
            for xi, yi in zip(X, y):
                pred = self.bias + sum(w * x for w, x in zip(self.weights, xi))
                error = pred - yi
                self.bias -= lr * error
                self.weights = [w - lr * error * x for w, x in zip(self.weights, xi)]

    def predict(self, xi):
        pred = self.bias + sum(w * x for w, x in zip(self.weights, xi))
        return max(0.0, min(1.0, pred))

class TLearner:
    """T-Learner (Two-Model Approach) for Heterogeneous Treatment Effect estimation."""
    def __init__(self):
        self.model_control = SimpleLinearRegressor()
        self.model_treated = SimpleLinearRegressor()

    def fit(self, data):
        X_control = [[d["stress"], d["tenure"], d["engagement"]] for d in data if d["treatment"] == 0]
        y_control = [d["outcome"] for d in data if d["treatment"] == 0]
        
        X_treated = [[d["stress"], d["tenure"], d["engagement"]] for d in data if d["treatment"] == 1]
        y_treated = [d["outcome"] for d in data if d["treatment"] == 1]

        if X_control:
            self.model_control.fit(X_control, y_control)
        if X_treated:
            self.model_treated.fit(X_treated, y_treated)

    def estimate_ite(self, xi):
        mu_0 = self.model_control.predict(xi)
        mu_1 = self.model_treated.predict(xi)
        return mu_1 - mu_0

def main():
    print("Initializing Aegis HealthTech Causal Uplift Demonstration...")
    
    # 1. Generate synthetic historical employee data
    dataset = generate_synthetic_data(n_samples=500)
    print(f"Generated {len(dataset)} synthetic employee telemetry records.")

    # 2. Train T-Learner
    t_learner = TLearner()
    t_learner.fit(dataset)
    print("T-Learner successfully fitted control and treatment response functions.")

    # 3. Evaluate specific user personas (Persuadable, Sleeping Dog, Sure Thing)
    test_personas = [
        {"name": "User A (Persuadable)", "features": [0.8, 1.5, 0.7]},
        {"name": "User B (Sleeping Dog)", "features": [0.8, 3.0, 0.2]},
        {"name": "User C (Sure Thing)",   "features": [0.2, 4.0, 0.9]}
    ]

    print("\n--- Individual Treatment Effect (ITE) Policy Evaluation ---")
    for persona in test_personas:
        xi = persona["features"]
        ite = t_learner.estimate_ite(xi)
        
        # Decision Policy Rule: Suppress if ITE <= 0
        action = "SEND NUDGE" if ite > 0.0 else "SUPPRESS (Fatigue Prevention)"
        
        print(f"\nPersona: {persona['name']}")
        print(f"  Features [Stress, Tenure, Engagement]: {xi}")
        print(f"  Estimated CATE (Tau): {ite:+.4f}")
        print(f"  Action Policy Decision: {action}")

    print("\nDemonstration completed successfully.")

if __name__ == "__main__":
    main()
