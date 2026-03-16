import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ── ГЕНЕРАЦИЯ ДАТАСЕТА (Titanic-like) ─────────────────────────────────────────
np.random.seed(42)
n = 891
pclass = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex    = np.random.choice(["male", "female"], n, p=[0.65, 0.35])
age    = np.where(np.random.rand(n) < 0.2, np.nan,
         np.where(pclass == 1, np.random.normal(38, 14, n).clip(1, 80),
         np.where(pclass == 2, np.random.normal(30, 13, n).clip(1, 80),
                  np.random.normal(25, 12, n).clip(1, 80))))
base_fare = np.where(pclass == 1, 80, np.where(pclass == 2, 20, 10))
fare      = np.random.exponential(base_fare, n).clip(0, 500)
survive_p = (np.where(sex == "female", 0.74, 0.19)
           + np.where(pclass == 1, 0.10, np.where(pclass == 2, 0.05, -0.05)))
survived  = (np.random.rand(n) < survive_p.clip(0, 1)).astype(int)
sibsp     = np.random.choice(range(9), n, p=[0.68, 0.23, 0.03, 0.02, 0.01, 0.01, 0.005, 0.005, 0.01])
parch     = np.random.choice(range(7), n, p=[0.76, 0.13, 0.09, 0.005, 0.005, 0.005, 0.005])
embarked  = np.random.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09]).astype(object)
embarked[np.random.choice(n, 2, replace=False)] = None

df = pd.DataFrame({
    "survived": survived, "pclass": pclass, "sex": sex, "age": age,
    "sibsp": sibsp, "parch": parch, "fare": fare, "embarked": embarked
})

# ── 1. ЗАГРУЗКА ДАННЫХ ────────────────────────────────────────────────────────
print("=== Первые строки ===")
print(df.head())
print("\n=== Shape ===", df.shape)
print("\n=== Info ===")
df.info()
print("\n=== Describe ===")
print(df.describe())

# ── 2. ОЧИСТКА ДАННЫХ ─────────────────────────────────────────────────────────
print("\n=== Пропущенные значения ===")
print(df.isnull().sum())

df = df.assign(
    age=df["age"].fillna(df["age"].median()),
    embarked=df["embarked"].fillna(df["embarked"].mode()[0])
)

print("\nПосле заполнения пропусков:")
print(df.isnull().sum())

print(f"\nДубликатов: {df.duplicated().sum()}")
df = df.drop_duplicates()

df = df.assign(
    sex=df["sex"].astype("category"),
    embarked=df["embarked"].astype("category"),
    pclass=df["pclass"].astype("category")
)

Q1, Q3 = df["fare"].quantile(0.25), df["fare"].quantile(0.75)
IQR = Q3 - Q1
df = df[(df["fare"] >= Q1 - 1.5 * IQR) & (df["fare"] <= Q3 + 1.5 * IQR)]
print(f"\nРазмер после удаления выбросов по fare: {df.shape}")

# ── 3. ФИЛЬТРАЦИЯ ДАННЫХ ─────────────────────────────────────────────────────
survivors_1st = df[(df["survived"] == 1) & (df["pclass"] == 1)]
print("\n=== Выжившие пассажиры 1-го класса ===")
print(survivors_1st[["sex", "age", "fare", "survived"]].head())

young_women = df[(df["sex"] == "female") & (df["age"] < 30) & (df["fare"] > 20)]
print(f"\nМолодые женщины (до 30) с fare > 20: {len(young_women)} чел.")

# ── 4. ГРУППИРОВКА И АГРЕГАЦИЯ ───────────────────────────────────────────────
print("\n=== Выживаемость по классу ===")
g1 = df.groupby("pclass", observed=True)["survived"].agg(
    survival_rate="mean", survived_total="sum", total="count"
)
print(g1.round(3))

print("\n=== Средний возраст и стоимость билета по полу ===")
g2 = df.groupby("sex", observed=True)[["age", "fare"]].agg(["mean", "median"])
print(g2.round(2))

print("\n=== Выживаемость по классу и полу ===")
g3 = df.groupby(["pclass", "sex"], observed=True)["survived"].mean().unstack().round(3)
print(g3)

# ── 5. ВИЗУАЛИЗАЦИЯ ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Titanic — Анализ данных", fontsize=16, fontweight="bold")

sns.barplot(data=df, x="pclass", y="survived", hue="sex", ax=axes[0, 0],
            palette="Set2", errorbar=None)
axes[0, 0].set_title("Выживаемость по классу и полу")
axes[0, 0].set_ylabel("Доля выживших")
axes[0, 0].set_xlabel("Класс")

df["age"].hist(bins=30, ax=axes[0, 1], color="steelblue", edgecolor="white")
axes[0, 1].set_title("Распределение возраста")
axes[0, 1].set_xlabel("Возраст")
axes[0, 1].set_ylabel("Количество")

sns.boxplot(data=df, x="pclass", y="fare", hue="pclass", legend=False,
            palette="Pastel1", ax=axes[1, 0])
axes[1, 0].set_title("Стоимость билета по классу")
axes[1, 0].set_ylabel("Fare")
axes[1, 0].set_xlabel("Класс")

corr = df[["survived", "age", "fare", "sibsp", "parch"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1, 1], linewidths=0.5, vmin=-1, vmax=1)
axes[1, 1].set_title("Корреляционная матрица")

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/titanic_plots.png", bbox_inches="tight")
print("\nГрафики сохранены -> titanic_plots.png")

# ── 6. ПРОВЕРКА ГИПОТЕЗ ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ГИПОТЕЗА 1 | t-test: возраст выживших vs не выживших")
print("H0: средний возраст одинаков у обеих групп")
print("H1: средний возраст различается")
print("=" * 60)
age_s  = df[df["survived"] == 1]["age"]
age_ns = df[df["survived"] == 0]["age"]
t_stat, p_val1 = stats.ttest_ind(age_s, age_ns)
print(f"t-статистика : {t_stat:.4f}")
print(f"p-value      : {p_val1:.4f}")
print("Вывод:", "H0 ОТВЕРГАЕТСЯ — средний возраст значимо различается"
      if p_val1 < 0.05 else "H0 ПРИНИМАЕТСЯ — значимых различий нет")

print("\n" + "=" * 60)
print("ГИПОТЕЗА 2 | Chi-square: зависимость пола и выживаемости")
print("H0: пол и выживаемость независимы")
print("H1: существует зависимость между полом и выживаемостью")
print("=" * 60)
ct = pd.crosstab(df["sex"], df["survived"])
chi2, p_val2, dof, _ = stats.chi2_contingency(ct)
print(f"Chi2-статистика : {chi2:.4f}")
print(f"p-value         : {p_val2:.6f}")
print(f"Степени свободы : {dof}")
print("Вывод:", "H0 ОТВЕРГАЕТСЯ — пол и выживаемость зависимы"
      if p_val2 < 0.05 else "H0 ПРИНИМАЕТСЯ — зависимости нет")

print("\n" + "=" * 60)
print("ГИПОТЕЗА 3 | ANOVA: стоимость билета различается по классам?")
print("H0: средние fare одинаковы во всех классах")
print("H1: хотя бы один класс отличается по fare")
print("=" * 60)
fare_groups = [df[df["pclass"] == cls]["fare"].dropna()
               for cls in df["pclass"].cat.categories]
f_stat, p_val3 = stats.f_oneway(*fare_groups)
print(f"F-статистика : {f_stat:.4f}")
print(f"p-value      : {p_val3:.6f}")
print("Вывод:", "H0 ОТВЕРГАЕТСЯ — средние fare по классам значимо различаются"
      if p_val3 < 0.05 else "H0 ПРИНИМАЕТСЯ — различий нет")

# ── 7. ИТОГ ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ИТОГ АНАЛИЗА")
print("=" * 60)
print(f"Итоговый датасет   : {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"Общая выживаемость : {df['survived'].mean():.1%}")
print(f"Выживаемость женщин: {df[df['sex']=='female']['survived'].mean():.1%}")
print(f"Выживаемость мужчин: {df[df['sex']=='male']['survived'].mean():.1%}")
print(f"Выживаемость 1 кл. : {df[df['pclass']==1]['survived'].mean():.1%}")
print(f"Выживаемость 3 кл. : {df[df['pclass']==3]['survived'].mean():.1%}")
print()
print("Ключевые выводы:")
print("  - Женщины выживали значительно чаще мужчин (Chi-square p < 0.05)")
print("  - Пассажиры 1-го класса имели наибольшие шансы выжить")
print("  - Стоимость билета значимо различается по классам (ANOVA p < 0.05)")
print("  - Возраст слабо связан с выживаемостью")
