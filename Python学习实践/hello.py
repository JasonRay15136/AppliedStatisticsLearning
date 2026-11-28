#mission_1
name = "Jason Ray"
year = 2026
year=str(year)
print(type(year))
print(f"My name is {name},I began learning Applied Statistics in {year}.")
#mission_2
scores=[94,86,92,76,68]
max_score=max(scores)
min_score=min(scores)
average_score=sum(scores)/len(scores)
print(f"Higest score : {max_score}")
print(f"Lowest score : {min_score}")
print(f"Average score : {average_score}")
#mission_3
for score in scores :
    if score >= 90:
        print(f"{score}:Excellent")
    elif score in range(80,89):
        print(f"{score}:Good")
    elif score in range(70,79):
        print(f"{score}:Medium")
    elif score in range(60,69):
        print(f"{score}:Pass")
    else:
        print(f"{score}:fail")
#mission_4
scores = [94, 86, 92, 76, 68, 55, 89, 100, 61, 47]
Number_of_students=len(scores)
max_score=max(scores)
min_score=min(scores)
average_score=sum(scores)/len(scores)
Excellent=Good=Medium=Passed=Pass=Fail=0
for score in scores :
    if score >= 90:
        print(f"{score}:Excellent")
        Excellent=Excellent+1
        Passed=Passed+1
    elif score in range(80,90):
        print(f"{score}:Good")
        Good=Good+1
        Passed=Passed+1
    elif score in range(70,80):
        print(f"{score}:Medium")
        Medium=Medium+1
        Passed=Passed+1
    elif score in range(60,70):
        print(f"{score}:Pass")
        Pass=Pass+1
        Passed=Passed+1
    else:
        print(f"{score}:Fail")
        Fail=Fail+1
print(f"Highest score : {max_score}")
print(f"Lowest score : {min_score}")
print(f"Average score : {average_score}")
print(f"Passed:{Passed}")
print(f"Failed:{Fail}")
print(f"Excellent:{Excellent}")
print(f"Good:{Good}")
print(f"Medium:{Medium}")
print(f"Pass:{Pass}")
print(f"Fail:{Fail}")
pass_rate=(Passed/len(scores))*100
print(f"Pass_rate is {pass_rate:.2f} %")







