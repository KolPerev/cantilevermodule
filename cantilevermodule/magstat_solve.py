import numpy as np
import pandas as pd
import os
from dolfin import *
from scipy import integrate

from .functions import x_for_len_beam
from .magstat_mesh import rect_mesh, circ_mesh

parameters["form_compiler"]["cpp_optimize"] = True
parameters["allow_extrapolation"] = True
ffc_options = {"optimize": True, "eliminate_zeros": True, "precompute_basis_const": True, "precompute_ip_const": True}

p_dict = {
    'l_beam': 5, # длина балки
    'h_beam': 0.5, # толщина балки
    'chi': 0.2, # магнитная восприимчивость балки
    'func': lambda x: x**3, #lambda x: x**3, # функция для формы изгиба балки
    'num_points': 100, # количество точек для разбиения функции

    'H0': 2, # вертикальная составляющая напряжённости внешнего магнитного поля
    'R_ext': 50, # радиус внешней области

    'lc': 0.05, # размер элемента внутри балки
    'k': 0.2, # коэффициент перед функцией роста размера элемента от балки к краю
    'show_mesh': False,
    # 'p': 1.0 # степень в функции роста размера элемента от балки к краю
}
def new_func(func, param=1.0):
    '''Определяет изменение функции изгиба. Для функции вида y=a*x^n это изменение параметра a.'''
    def f2(x): return param*func(x)
    return f2


def magstat_potencial_solve(func, l_beam=p_dict['l_beam'], h_beam=p_dict['h_beam'], chi=p_dict['chi'], 
                            num_points=p_dict['num_points'], H0=p_dict['H0'], R_ext=p_dict['R_ext'], 
                            lc=p_dict['lc'], mesh_k=p_dict['k'], file='meshes/beam', show_mesh=p_dict['show_mesh']):
    '''Возвращает поле потенциала psi и значение магнитной энергии для балки'''
    
    class tags:
        space = 0
        sample = 1
    
    vH0 = Constant((0.0, H0))
    os.makedirs('meshes', exist_ok=True)
    mesh, subdom = rect_mesh(file, func, R_ext, length=l_beam, num_points=num_points, 
                             change_mesh=0, k=mesh_k, lc=lc, h=h_beam, show_mesh=show_mesh)
    dx_all = Measure("dx")(subdomain_data=subdom)
    mesh_sample = SubMesh(mesh, subdom, tags.sample)
    mesh_space = SubMesh(mesh, subdom, tags.space)

    # sub_Rext = CompiledSubDomain("(sqrt(x[0]*x[0] + x[1]*x[1]) > R - eps) && on_boundary", R=R_ext, eps=1e-2)
    sub_Rext = CompiledSubDomain("on_boundary", R=R_ext, eps=1e-2)

    V1 = FunctionSpace(mesh, "Lagrange", 1)
    Vv0 = VectorFunctionSpace(mesh, "Discontinuous Lagrange", 0)

    boundaries = MeshFunction("size_t", mesh, 1)
    boundaries.set_all(0)
    sub_Rext.mark(boundaries, 2)

    bcs = [DirichletBC(V1, Constant(0), sub_Rext), ]

    vpsi = TestFunction(V1)  # Test functiont
    psi = Function(V1)  # Displacement from previous iteration

    a = inner(grad(psi), grad(vpsi))
    chi = Constant(chi)
    F = (a * dx_all + 4 * pi * chi * a * dx_all(tags.sample)
        - 4 * pi * chi * inner(vH0, grad(vpsi)) * dx_all(tags.sample))
    
    solve(F == 0, psi, bcs, form_compiler_parameters=ffc_options)
    
    return psi, assemble(-0.5*chi*inner(vH0-grad(psi), vH0)*dx_all(tags.sample))


def magstat_energy_list(parametr_list, **parameters):
    file = 'meshes/beam'
    energy_list = [magstat_potencial_solve(func=new_func(p_dict['func'], param=param), 
                                           file=file+str(round(param, 2)), **parameters)[1] 
                   for param in parametr_list]
    return energy_list


def magelastic_energy_list(parametr_list, l_beam=p_dict['l_beam'], func=p_dict['func'], num_points=p_dict['num_points'], 
                           H0=p_dict['H0'], **kwargs):
    energy_list = []
    for param in parametr_list:
        func2 = new_func(func, param=param)
        x_start = 0.0
        if func2(x_start) == func2(x_start+l_beam) == func2(125): # для случая y=0
            x_coord = l_beam
        else:
            x_list = [x_start]
            for i in range(1, num_points):
                x1 = x_for_len_beam(l_beam/num_points, func2, x_list[i-1])
                x_list.append(x1)
            x_coord = x_list[-1] # находим такой икс, что длина ломаной (кривая аппроксимируется прямыми) равна длине балки
        integr_func = lambda x: -9 * (param*H0) ** 2 * x ** 4 / sqrt(1 + 9 * param ** 2 * x ** 4) / l_beam # вид подынтегральной функции для y=ax^3
        value, err = integrate.quad(integr_func, 0.0, x_coord) # расчёт энергии
        energy_list.append(value)
    
    return energy_list


def get_q_value(parameter_list=np.linspace(0.0, 1.0, 11), save=True, filename='q_data', **parameters):
    '''Возвращает значение коэффициента q и записывает в файл в папке result'''
    energy_list = magstat_energy_list(parameter_list, **parameters)
    energy_list_shift = [(energ - energy_list[0]) for energ in energy_list] # сдвиг в ноль
    energy_list_elast = magelastic_energy_list(parameter_list, **parameters)
    k1 = least_squares_fit(np.array(energy_list_elast), np.array(energy_list_shift))
    if save:
        os.makedirs('results', exist_ok=True)
        if 'chi' in parameters.keys():
            c = parameters['chi']
        else:
            c = p_dict['chi']
        pd.DataFrame({"chi": [c], "q": [round(k1, 3)]}).to_csv(f"results/{filename}.csv")
    return round(k1, 3)


def get_q_list(chi_list, parameter_list=np.linspace(0.0, 1.0, 11), filename='chi_q_data', **parameters):
    '''Возвращает список коэффициентов q в зависимости от магнитной восприимчивости'''
    q_list = [get_q_value(parameter_list, save=False, chi=chi, **parameters) for chi in chi_list]
    
    os.makedirs('results', exist_ok=True)
    pd.DataFrame({"chi": chi_list, "q": q_list}).to_csv(f"results/{filename}.csv")
    return q_list


def least_squares_fit(x, y):
    if len(x) != len(y):
        raise ValueError("Длины массивов x и y должны совпадать.")
    
    denominator = np.sum(x ** 2)
    if denominator == 0:
        raise ValueError("Сумма квадратов x равна нулю (деление на ноль).")
    
    k = np.sum(x * y) / denominator
    return k