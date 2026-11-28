#mission_6
import pandas as pd

data = {
    "name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "score": [94, 86, 76, 68, 55]
}

df = pd.DataFrame(data)

students_number=len(df["name"])
print(students_number)
lowest_score=min(df["score"])
print(lowest_score)
total_score=sum(df["score"])
print(total_score)
average_score=total_score/students_number
print(average_score)
highest_score=max(df["score"])
print(highest_score)
print("=====================================================")
passed_students=df[df["score"]>=60]
print(passed_students)
excellent_students=df[df["score"]>=90]
print(excellent_students)
failed_students=df[df["score"]<60]
print(failed_students)
print("=====================================================")
print(df.head())
print(df.shape)
print(df.columns)
print(df.describe())

def get_grade(score):
    if 0<=score<=100 :
        if score>=90:
            grade="Excellent"
            return grade
        elif score>=80:
            grade="Good"
            return grade
        elif score>=70:
            grade="Medium"
            return grade
        elif score>=60:
            grade="Pass"
            return grade
        else:
            grade="Fail"
            return grade
    else:
        print("Invalid score!")
df["grade"]=df["score"].apply(get_grade)
print(df)
print("-------------------------------------------------------------")
print(get_grade)
print(get_grade(94))

my_function = get_grade
print(my_function(86))
#mission_7A
df.to_csv("students.csv", index=False)
new_df = pd.read_csv("students.csv")
print(new_df)