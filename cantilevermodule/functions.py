import numpy as np
import scipy.optimize


def x_for_len_beam(l, func, x1):
    '''Возвращает координату x точки, находящейся на расстоянии l от точки x1 для функции func'''
    y1 = func(x1)
    eq = lambda x: (x1 - x) ** 2 + (y1 - func(x)) ** 2 - l*l
    root = scipy.optimize.brenth(eq, x1, x1+l)
    return root


def points_beam_for_height(x_list, y_list, height):
    '''Возвращает список координат точек, находящихся на расстоянии h/2 от заданных точек.
    Используется для создания геометрии балки по заданной функции изгиба средней линии.'''
    points_list = []
    const1, const2 = 0, 0
    num_points = len(x_list)
    for i, x in enumerate(x_list):
        if i < num_points - 1:
            if (y_list[i + 1] - y_list[i]) != 0:
                const1 = (x - x_list[i + 1]) / (y_list[i + 1] - y_list[i])
            else:
                const1 = (x - x_list[i + 1]) / 0.001
            const2 = height * 0.5 / (1 + const1 ** 2) ** 0.5
        xn1 = x + const2
        xn2 = x - const2
        yn1 = y_list[i] + const1 * const2
        yn2 = y_list[i] - const1 * const2
        points_list.append([xn1, yn1, 0])
        points_list.append([xn2, yn2, 0])

    return points_list


def curve_points_with_len(func, l=1.0, num_points=10, x_start=0.0, height=1.0):
    '''Создаёт список точек вдоль заданной функции так, чтобы последняя находилась на расстоянии l.
    Возвращает список координат точек на расстоянии h/2 от средней линии.'''
    if func(x_start) == func(x_start+l) == func(125): # функция равна константе
        x_list = np.linspace(0, l, num_points)
    else:
        x_list = [x_start]
        for i in range(1, num_points):
            x = x_for_len_beam(l/num_points, func, x_list[i-1])
            x_list.append(x)
    y_list = [func(x) for x in x_list]
    points_list = points_beam_for_height(x_list=x_list, y_list=y_list, height=height)
    return points_list
    


def curve_points(func, num_points=10, x_start=.0, x_end=1.0, height=1.0):
    '''Равномерно делит отрезок вдоль x, по полученным точкам рисует функцию.
    Возвращает список точек на расстоянии h/2.'''
    x_list = list(np.linspace(x_start, x_end, num_points))
    y_list = [func(x) for x in x_list]
    points_list = points_beam_for_height(x_list=x_list, y_list=y_list, height=height)
    return points_list


def parametric_curve_points(func, num_points=10, t_end=1, height=1.0):
    '''Использует параметрическую кривую для создания средней линии балки.
    Возвращает список точку на расстоянии h/2.'''
    t_list = np.linspace(0, t_end, num_points)
    x_list, y_list = [], []
    for t in t_list:
        xyz = func(t)
        x_list.append(xyz[0])
        y_list.append(xyz[1])
    points_list = points_beam_for_height(x_list=x_list, y_list=y_list, height=height)
    return points_list
    