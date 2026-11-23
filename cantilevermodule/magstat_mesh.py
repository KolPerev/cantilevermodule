import gmsh
import math
import os
import sys

from .functions import curve_points, curve_points_with_len, parametric_curve_points
from dolfin import *


def circ_mesh(file, outer_radius=1.0, inner_radius=0.3, lc=0.1, k=0.2, p=1.0):
    '''Возвращает сетку из внешней и внутренней круговых областей.'''
    set_log_active(False)
    gmsh.initialize()
    
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    gmsh.model.add("circle_with_circle")
    # gmsh.option.setNumber("Mesh.MeshSizeMax", 100)
    outer_disk = gmsh.model.occ.addDisk(0, 0, 0, outer_radius, outer_radius)
    inner_disk = gmsh.model.occ.addDisk(0, 0, 0, inner_radius, inner_radius)
    gmsh.model.occ.synchronize()
    # делит на две части
    gmsh.model.occ.fragment([(2, outer_disk)], [(2, inner_disk)])
    
    # Синхронизация геометрии с моделью
    gmsh.model.occ.synchronize()
    
    gmsh.model.addPhysicalGroup(2, [outer_disk], tag=0)
    gmsh.model.setPhysicalName(2, 0, "Outer_circle")
    
    # Физическая группа для внутреннего круга
    gmsh.model.addPhysicalGroup(2, [inner_disk], tag=1)
    gmsh.model.setPhysicalName(2, 1, "Inner_circle")

    # Задаем размер элементов сетки
    gmsh.model.mesh.field.add("MathEval", 1)

    rs = "(x*x + y*y)^0.5"
    equation = f"max({lc}, {lc} + {k}*abs({rs} - 1)^({p-1})*({rs} - 1))"
    gmsh.model.mesh.field.setString(1, "F", equation)
    gmsh.model.mesh.field.setAsBackgroundMesh(1)

    gmsh.option.setNumber("Mesh.MshFileVersion", 2.0)
    
    # Генерация сетки
    gmsh.model.mesh.generate(2)

    gmsh.write(f"{file}.msh")
    if 'close' not in sys.argv:
        gmsh.fltk.run()
    gmsh.finalize()

    os.system(f"dolfin-convert {file}.msh {file}.xml")
    mesh = Mesh(f'{file}.xml')
    subdom = MeshFunction("size_t", mesh, f"{file}_physical_region.xml")
    return mesh, subdom,

def rect_mesh(file, func, outer_radius, mesh_size=0.3, length=1.0, h=0.5, num_points=20, change_mesh=0,
              lc_circle=0.3, k=0.2, p=1.0):
    '''Возвращает сетку из внешней области в виде круга и балки внутри.'''
    set_log_active(False)
    # Инициализация библиотеки gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0) # отключили вывод в терминал
    # gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    # gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 1)
    # gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    # gmsh.option.setNumber("Mesh.Algorithm", 6)
    # Создаем новую модель
    gmsh.model.add("beam_mesh")
    # Внешняя область
    outer_disk = gmsh.model.occ.addDisk(0, 0, 0, outer_radius, outer_radius)

    # Создаем точки для внутреннего прямоугольника
    x_start = 0
    x_end = length
    t_end = math.pi/2
    if change_mesh == 1:
        points = curve_points(func, num_points=num_points, x_start=x_start, x_end=x_end, height=h)
    elif change_mesh == 2:
        points = parametric_curve_points(func, num_points, t_end, height=h)
    else:
        points = curve_points_with_len(func, l=length, num_points=num_points, x_start=x_start, height=h)
    for p in points:
        # p[0] -= x_end*0.5
        p[0] -= points[-1][0]*0.5
    mesh_points = [gmsh.model.occ.addPoint(*p) for p in points]

    # Создаем линии для внутреннего прямоугольника
    mesh_lines = [gmsh.model.occ.addLine(mesh_points[0], mesh_points[1])]
    for i in range(1, num_points*2-2, 2):
        mesh_lines.append(gmsh.model.occ.addLine(mesh_points[i], mesh_points[i+2]))
    mesh_lines.append(gmsh.model.occ.addLine(mesh_points[-1], mesh_points[-2]))
    for i in range(num_points*2 - 2, 0, -2):
        mesh_lines.append(gmsh.model.occ.addLine(mesh_points[i], mesh_points[i - 2]))

    # Создаем контур кантилевера
    loop2 = gmsh.model.occ.addCurveLoop(mesh_lines)
    plane_surface2 = gmsh.model.occ.addPlaneSurface([loop2])
    # gmsh.model.occ.synchronize()
    out_entities, out_map = gmsh.model.occ.fragment([(2, outer_disk)], [(2, plane_surface2)])

    # Получаем НОВЫЕ теги поверхностей
    new_disk_entities = out_map[0]   # список кортежей (dim, tag) для диска
    new_beam_entities = out_map[1]   # список кортежей (dim, tag) для балки

    # Извлекаем только теги (без размерности)
    new_disk_tags = [tag for dim, tag in new_disk_entities if dim == 2]
    new_beam_tags = [tag for dim, tag in new_beam_entities if dim == 2]
    disk_only_tags = [tag for tag in new_disk_tags if tag not in new_beam_tags]
    
    # print(f"Новые теги диска: {new_disk_tags}")
    # print(f"Старые теги диска: {[outer_disk]}")
    # print(f"Новые теги балки: {new_beam_tags}")
    # print(f"Старые теги балки: {[plane_surface2]}")
    
    # Синхронизируем геометрию
    gmsh.model.occ.synchronize()
    
    disk_pg = gmsh.model.addPhysicalGroup(2, disk_only_tags, tag=0)
    gmsh.model.setPhysicalName(2, disk_pg, "Disk")

    beam_pg = gmsh.model.addPhysicalGroup(2, new_beam_tags, tag=1)
    gmsh.model.setPhysicalName(2, beam_pg, "Beam")
    
    # Область 1 (внешняя)
    # gmsh.model.addPhysicalGroup(2, [outer_disk], 0)
    # gmsh.model.setPhysicalName(2, 0, "Outer_region")
    # # Область 2 (внутренняя)
    # gmsh.model.addPhysicalGroup(2, [plane_surface2], 1)
    # gmsh.model.setPhysicalName(2, 1, "Inner_region")

    # Задаем размер элементов сетки
    # gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)
    
    # Задаем размер элементов сетки
    # gmsh.model.mesh.field.add("MathEval", 1)
    # rs = "(x*x + y*y)^0.5"
    # equation = f"max({lc_circle}, {lc_circle} + {k}*abs({rs} - 1)^({p-1})*({rs} - 1))"
    # gmsh.model.mesh.field.setString(1, "F", equation)
    # gmsh.model.mesh.field.setAsBackgroundMesh(1)
    lc_beam = 0.1
    lc_circle = 4.0
    # lc_circle, lc_beam = lc_beam, lc_circle
    transition_distance = 1.0
    
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", [loop2])
    
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", lc_beam)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", lc_circle)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", transition_distance)
    # 5. Устанавливаем фоновую сетку
    # gmsh.model.mesh.field.add("MathEval", 3)
    # F2 - это значение из Threshold (ID=2)
    # F1 - это расстояние из Distance (ID=1)
    # Формула: линейная интерполяция + нелинейная коррекция
    # equation = f"F2 + ({lc_circle} - {lc_beam}) * (F1/{transition_distance})^{p} * (1 - F1/{transition_distance})"
    # gmsh.model.mesh.field.setString(3, "F", equation)

    # 5. Устанавливаем фоновую сетку
    # Если используете MathEval (нелинейный закон):3
    gmsh.model.mesh.field.setAsBackgroundMesh(2)
    
    # Генерируем 2D сетку
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.0)
    gmsh.model.mesh.generate(2)

    # Сохраняем сетку в файл
    gmsh.write(f"{file}.msh")
    
    # посмотреть на сетку
    # if 'close' not in sys.argv:
    #     gmsh.fltk.run()

    # Завершаем работу с gmsh
    gmsh.finalize()

    os.system(f"dolfin-convert {file}.msh {file}.xml")
    mesh = Mesh(f'{file}.xml')
    subdom = MeshFunction("size_t", mesh, f"{file}_physical_region.xml")
    return mesh, subdom,