import pandas as pd

data = {
    "name": [" alice ", "BOB", "Charlie", "david", "Eva", "BOB", "Frank ", " grace"],
    "score": ["98", "86", "unknown", "68", None, "86", "91", "105"],
    "age": ["23", "25", "24", "22", "26", "25", "24", "27"]
}
def get_grade(score):
    if 0<=score<=100 :
        if score>=90:
            return "Excellent"
        elif score>=80:
            return "Good"
        elif score>=70:
            return "Medium"
        elif score>=60:
            return "Pass"
        else:
            return "Fail"
    else:
        return "Invalid score!"

df = pd.DataFrame(data)
df_adjusted=df.copy()
df_adjusted["name"]=df_adjusted["name"].str.strip().str.lower().str.title()
df_adjusted_dropped_duplicate=df_adjusted.drop_duplicates().copy()
df_adjusted_dropped_duplicate["age"] =pd.to_numeric(df_adjusted_dropped_duplicate["age"],errors="coerce")
df_adjusted_dropped_duplicate["score"] =pd.to_numeric(df_adjusted_dropped_duplicate["score"],errors="coerce")
df_adjusted_dropped_duplicate["score"]=df_adjusted_dropped_duplicate["score"].mask((df_adjusted_dropped_duplicate["score"]>100)|(df_adjusted_dropped_duplicate["score"]<0))
mean_score=df_adjusted_dropped_duplicate["score"].mean()
df_filled=df_adjusted_dropped_duplicate.fillna({"score":mean_score})
df_filled["grade"]=df_filled["score"].apply(get_grade)
df_filled["adjusted_score"]=df_filled["score"]+5
df_filled["adjusted_score"]=df_filled["adjusted_score"].clip(upper=100)
df_clean=df_filled[(df_filled["age"]>=24)&(df_filled["adjusted_score"]>=80)]
df_clean=df_clean[["name","age","score","adjusted_score","grade"]].sort_values(by="adjusted_score",ascending=False)
print(df_clean)