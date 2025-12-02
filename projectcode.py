
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from deap import base, creator, tools, algorithms
import random
import warnings

warnings.filterwarnings('ignore')


print("=" * 60)
print("LOAN PREDICTION SYSTEM - GA + KNN")
print("=" * 60)

df = pd.read_csv('loan-train.csv')


df = df.drop('Loan_ID', axis=1)


df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
df['Married'].fillna(df['Married'].mode()[0], inplace=True)
df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median(), inplace=True)
df['Credit_History'].fillna(df['Credit_History'].median(), inplace=True)


df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})


df = pd.get_dummies(df, columns=['Gender', 'Married', 'Dependents', 'Education',
                                 'Self_Employed', 'Property_Area'], drop_first=True)


X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print(f"\nFeatures (D): {X.shape[1]} (after preprocessing)")
print(f"Total samples: {X.shape[0]}")
print(f"Feature names: {list(X.columns)}")


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=50, stratify=y
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")


print("\n" + "=" * 60)
print("BASELINE MODEL - KNN WITH ALL FEATURES")
print("=" * 60)

knn_baseline = KNeighborsClassifier(n_neighbors=7, weights='distance', metric='manhattan')
knn_baseline.fit(X_train, y_train)
y_pred_baseline = knn_baseline.predict(X_test)

acc_baseline = accuracy_score(y_test, y_pred_baseline)
prec_baseline = precision_score(y_test, y_pred_baseline)
rec_baseline = recall_score(y_test, y_pred_baseline)
f1_baseline = f1_score(y_test, y_pred_baseline)

print(f"\nUsing all {X.shape[1]} features")
print(f"Accuracy:  {acc_baseline:.3f} ({acc_baseline * 100:.1f}%)")
print(f"Precision: {prec_baseline:.3f} ({prec_baseline * 100:.1f}%)")
print(f"Recall:    {rec_baseline:.3f} ({rec_baseline * 100:.1f}%)")
print(f"F1-Score:  {f1_baseline:.3f} ({f1_baseline * 100:.1f}%)")

print("\nConfusion Matrix (Baseline):")
cm_baseline = confusion_matrix(y_test, y_pred_baseline)
print(cm_baseline)


print("\n" + "=" * 60)
print("GENETIC ALGORITHM - FEATURE SELECTION")
print("=" * 60)


if hasattr(creator, "FitnessMax"):
    del creator.FitnessMax
if hasattr(creator, "Individual"):
    del creator.Individual



def evaluate(individual):
    if sum(individual) == 0:
        return (0.0,)

    cols = [i for i, bit in enumerate(individual) if bit]


    knn_temp = KNeighborsClassifier(n_neighbors=7, weights='distance', metric='manhattan')


    scores = cross_val_score(knn_temp, X_train[:, cols], y_train,
                             cv=5, scoring='f1')
    return (scores.mean(),)



creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
n_feat = X_train.shape[1]

toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_feat)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxUniform, indpb=0.5)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)


random.seed(123)
np.random.seed(123)

pop = toolbox.population(n=100)
hof = tools.HallOfFame(1)

print("\nGA Configuration:")
print("  Population size: 100")
print("  Generations: 50")
print("  Crossover probability: 0.8")
print("  Mutation probability: 0.3")
print("  Tournament size: 3")


stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register("avg", np.mean)
stats.register("std", np.std)
stats.register("min", np.min)
stats.register("max", np.max)

print("\nRunning genetic algorithm...")


pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.8, mutpb=0.3,
                                   ngen=50, stats=stats,
                                   halloffame=hof, verbose=False)


best = hof[0]
selected_features = [i for i, b in enumerate(best) if b]

print(f"\n✓ GA optimization complete!")
print(f"  Best CV F1-Score: {best.fitness.values[0]:.4f}")
print(f"  Features selected: {len(selected_features)} out of {n_feat}")

feature_names = X.columns.tolist()
selected_feature_names = [feature_names[i] for i in selected_features]
print(f"  Selected features: {selected_feature_names}")


print("\n" + "=" * 60)
print("OPTIMIZED MODEL - KNN WITH GA-SELECTED FEATURES")
print("=" * 60)


knn_optimized = KNeighborsClassifier(n_neighbors=7, weights='distance', metric='manhattan')
knn_optimized.fit(X_train[:, selected_features], y_train)
y_pred_optimized = knn_optimized.predict(X_test[:, selected_features])

# Calculate metrics
acc_optimized = accuracy_score(y_test, y_pred_optimized)
prec_optimized = precision_score(y_test, y_pred_optimized)
rec_optimized = recall_score(y_test, y_pred_optimized)
f1_optimized = f1_score(y_test, y_pred_optimized)

print(f"\nUsing {len(selected_features)} selected features")
print(f"Accuracy:  {acc_optimized:.3f} ({acc_optimized * 100:.1f}%)")
print(f"Precision: {prec_optimized:.3f} ({prec_optimized * 100:.1f}%)")
print(f"Recall:    {rec_optimized:.3f} ({rec_optimized * 100:.1f}%)")
print(f"F1-Score:  {f1_optimized:.3f} ({f1_optimized * 100:.1f}%)")

print("\nConfusion Matrix (Optimized):")
cm_optimized = confusion_matrix(y_test, y_pred_optimized)
print(cm_optimized)
print(f"\nTP={cm_optimized[1, 1]}, TN={cm_optimized[0, 0]}, FP={cm_optimized[0, 1]}, FN={cm_optimized[1, 0]}")


print("\n" + "=" * 60)
print("PERFORMANCE COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Baseline': [
        f"{acc_baseline * 100:.1f}%",
        f"{prec_baseline * 100:.1f}%",
        f"{rec_baseline * 100:.1f}%",
        f"{f1_baseline * 100:.1f}%"
    ],
    'Optimized': [
        f"{acc_optimized * 100:.1f}%",
        f"{prec_optimized * 100:.1f}%",
        f"{rec_optimized * 100:.1f}%",
        f"{f1_optimized * 100:.1f}%"
    ],
    'Improvement': [
        f"{(acc_optimized - acc_baseline) * 100:+.1f}%",
        f"{(prec_optimized - prec_baseline) * 100:+.1f}%",
        f"{(rec_optimized - rec_baseline) * 100:+.1f}%",
        f"{(f1_optimized - f1_baseline) * 100:+.1f}%"
    ]
})

print("\n", comparison.to_string(index=False))

