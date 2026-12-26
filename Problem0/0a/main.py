from point import Point
from circle import Circle
from cylinder import Cylinder


p1=Point(1,2)
p2=Point(4,6)

print(f"p1+p2={p1+p2}")
print(f"p1*3={p1*3}")
print(f"Distance={p1.distance_to(p2):.2f}")

c1=Circle(3)
print(f"Circle area={c1.get_area():.2f}")

cyl1=Cylinder(3,5)
print(f"Cylinder surface area={cyl1.get_area():.2f}")
print(f"Cylinder volume={cyl1.get_volume():.2f}")


try:
    c2=Circle(-1)
except ValueError as e:
    print(f"{e}")    