scores = {
    "Alice": 94,
    "Bob": 86,
    "Charlie": 76,
    "David": 68,
    "Eva": 55,
    "Frank": 91,
    "Grace": 100,
    "Henry": 61,
    "Ivy": 47,
    "Jack": 89
}
passed=0
failed=0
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
students_number=0
print("===== Student Report =====")
for name, score in scores.items():
    grade=get_grade(score)
    print(f"{name}:{score} - {grade}")
    students_number+=1
    if 60<=score<=100:
        passed+=1
    elif 0<=score<60:
        failed+=1
    else:
        print("Invalid score!")

    if score == max(scores.values()):
        top_student_score = max(scores.values())
        top_student_name = name
    elif score == min(scores.values()):
        bottom_student_score = min(scores.values())
        bottom_student_name=name
    else:
        continue
print("===== Class Statistics =====")
print(f"Number of students:{students_number}")
print(f"Highest:{top_student_name} - {top_student_score}")
print(f"Lowest:{bottom_student_name} - {bottom_student_score}")
average_score=sum(scores.values())/len(scores.values())
print(f"Average score:{average_score}")
print(f"Passed:{passed}")
print(f"Failed:{failed}")
pass_rate=(passed/len(scores.values()))*100
print(f"Pass rate:{pass_rate:.2f}%")