import math


class Circle:
    def __init__(self,radius=1.0):
        self.radius=radius

    @property
    def radius(self):
        return self._radius
    @radius.setter
    def radius(self,value):
        if value<0:
            raise ValueError("Radius shall be non-negative")
        else: 
            self._radius=value
    @radius.deleter
    def radius(self):
        del self._radius   


    def __str__(self):
        return f"Circle(radius={self._radius})"      

    def get_area(self):
        return math.pi*self._radius**2

    
