import math

class Point:
    def __init__(self,x=0,y=0):
        self.x=x
        self.y=y

    def __str__(self):
        return f"({self.x},{self.y})"    


    def __add__(self, a):
        return Point(x=self.x+a.x,y=self.y+a.y)

    def __mul__(self,k):
        return Point(x=self.x*k,y=self.y*k)

    def distance_to(self,b):
        return math.sqrt((self.x-b.x)**2+(self.y-b.y)**2)





