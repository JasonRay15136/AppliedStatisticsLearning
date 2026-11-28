#mission_5
def get_grade(score):
    if 0<=score<=100:
        if score >=90:
            grade="Excellent"
            return grade
        elif score<90 and score>=80:
            grade="Good"
            return grade
        elif 70<=score<80:
            grade="Medium"
            return grade
        elif 60<=score<70:
            grade="Pass"
            return grade
        elif score<60:
            grade="Fail"
            return grade
    else:
        return("Invalid score!")
scores = [100, 90, 80, 70, 60, 59, 0, 101, -1]
for score in scores:
    grade = get_grade(score)
    print(f"{score}: {grade}")



