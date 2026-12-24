# AI-generated illustrative interview demo. Review before running.
"""
NovaCart Uplift Modeling Demonstration
Python 3.12 Standard Library Implementation
"""

import math

def simulate_data(n_samples: int = 2000) -> tuple[list[list[float]], list[int], list[int]]:
    """Generates synthetic observational data with confounding."""
    features = []
    treatments = []
    outcomes = []
    
    for i in range(n_samples):
        x1 = (math.sin(i * 12.9898) + 1.0) / 2.0
        x2 = float(i % 6)
        x3 = 10.0 + ((math.cos(i * 78.233) + 1.0) / 2.0) * 990.0
        
        x = [x1, x2, x3]
        
        propensity_logit = -1.0 + 2.0 * x1 + 0.3 * x2 - 0.001 * x3
        propensity = 1.0 / (1.0 + math.exp(-propensity_logit))
        
        treatment_prob_checker = (math.sin(i * 43.321) + 1.0) / 2.0
        w = 1 if treatment_prob_checker < propensity else 0
        
        tau = 0.4 if (0.4 <= x1 < 0.8 and x2 <= 3.0) else (-0.1 if x1 >= 0.8 else 0.05)
        
        base_retention = 0.8 - 0.5 * x1 - 0.05 * x2
        base_retention = max(0.0, min(1.0, base_retention))
        
        y_prob = base_retention + w * tau
        y_prob = max(0.0, min(1.0, y_prob))
        
        outcome_checker = (math.cos(i * 19.191) + 1.0) / 2.0
        y = 1 if outcome_checker < y_prob else 0
        
        features.append(x)
        treatments.append(w)
        outcomes.append(y)
        
    return features, treatments, outcomes

def simple_linear_fit(x_data: list[list[float]], y_data: list[int]) -> list[float]:
    """Fits a simple linear regression using normal equations via Gauss-Jordan elimination."""
    n = len(x_data)
    if n == 0:
        return []
    
    X = [[1.0] + row for row in x_data]
    p = len(X[0])
    
    XtX = [[0.0] * p for _ in range(p)]
    for row in X:
        for i in range(p):
            for j in range(p):
                XtX[i][j] += row[i] * row[j]
                
    Xty = [0.0] * p
    for idx, row in enumerate(X):
        y_val = float(y_data[idx])
        for i in range(p):
            Xty[i] += row[i] * y_val
            
    aug = [XtX[i] + [Xty[i]] for i in range(p)]
    
    for i in range(p):
        max_row = i
        for k in range(i + 1, p):
            if abs(aug[k][i]) > abs(aug[max_row][i]):
                max_row = k
        aug[i], aug[max_row] = aug[max_row], aug[i]
        
        if abs(aug[i][i]) < 1e-9:
            continue
            
        for k in range(i + 1, p):
            c = aug[k][i] / aug[i][i]
            for j in range(i, p + 1):
                aug[k][j] -= c * aug[i][j]
                
    beta = [0.0] * p
    for i in range(p - 1, -1, -1):
        if abs(aug[i][i]) < 1e-9:
            beta[i] = 0.0
            continue
        val = aug[i][p]
        for j in range(i + 1, p):
            val -= aug[i][j] * beta[j]
        beta[i] = val / aug[i][i]
        
    return beta

def predict_linear(row: list[float], beta: list[float]) -> float:
    x_aug = [1.0] + row
    pred = sum(b * val for b, val in zip(beta, x_aug))
    return max(0.0, min(1.0, pred))

def main() -> None:
    print("Initializing NovaCart Causal Uplift Modeling Demonstration...")
    
    features, treatments, outcomes = simulate_data(n_samples=2500)
    
    x_control = [f for f, w in zip(features, treatments) if w == 0]
    y_control = [y for y, w in zip(outcomes, treatments) if w == 0]
    
    x_treated = [f for f, w in zip(features, treatments) if w == 1]
    y_treated = [y for y, w in zip(outcomes, treatments) if w == 1]
    
    print(f"Data split complete: Control size = {len(x_control)}, Treated size = {len(x_treated)}")
    
    beta_control = simple_linear_fit(x_control, y_control)
    beta_treated = simple_linear_fit(x_treated, y_treated)
    
    print("Stage 1 base models successfully estimated via linear regression.")
    
    sample_users = [
        [0.2, 1.0, 50.0],   # Profile A: Low churn risk, few tickets (Sure Thing)
        [0.7, 1.0, 200.0],  # Profile B: Moderate churn risk, few tickets (Persuadable)
        [0.9, 4.0, 800.0]   # Profile C: High risk, many tickets (Sleeping Dog)
    ]
    
    print("\nIndividual Treatment Effect (ITE / CATE) Predictions (T-Learner):")
    for idx, user in enumerate(sample_users):
        pred_c = predict_linear(user, beta_control)
        pred_t = predict_linear(user, beta_treated)
        cate = pred_t - pred_c
        print(f"  User Profile {chr(65 + idx)} {user}: Estimated Uplift (CATE) = {cate:.4f}")
        
    print("\nDemonstration complete. Causal inference framework executed successfully.")

if __name__ == "__main__":
    main()
