#mission_6A
scores = {
    "Alice": 94,
    "Bob": 86,
    "Charlie": 76,
    "David": 68,
    "Eva": 55
}
print(scores["Bob"])
scores["David"]=75
scores["Frank"]=91
print(scores)
#mission_6B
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
for name, score in scores.items():
    grade=get_grade(score)
    print(f"{name}:{score}-{grade}")
#mission_6C
for name, score in scores.items():
    if score==max(scores.values()):
        Top_student_score=max(scores.values())
        Top_student_name=name
    else:
        continue
print(f"Top student:{name}")
print(f"Top score:{Top_student_score}")


