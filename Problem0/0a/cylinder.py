from circle import Circle
import math

class Cylinder(Circle):
    def __init__(self,radius=1.0,height=1.0):
        super().__init__(radius)
        self.height=height

    @property
    def height(self):
        return self._height

    @height.setter
    def height(self,value):
        if value<0:
            raise ValueError("height must be non-negative")
        self._height=value

    @height.deleter
    def height(self):
        del self._height      


    def get_area(self):
        return 2*math.pi*self.radius*(self.height+self.radius)

    def get_volume(self):
        return super().get_area()*self.height



    