import pandas as pd
import statsmodels.formula.api as smf
df = pd.read_csv("student-por.csv", sep=";")
model = smf.ols(formula="G3 ~ studytime+absences", data=df)
results = model.fit()
df["predicted_G3"] = results.fittedvalues
#HC3检验
robust_results=results.get_robustcov_results(cov_type="HC3")
print(results.summary())
print(robust_results.summary())