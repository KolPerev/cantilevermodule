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


def magstat_potencial_solve(beam_parameters: dict, outer_parameters: dict, mesh_parameters: dict, file='meshes/beam'):
    '''Возвращает поле потенциала psi и значение магнитной энергии для балки'''
    l_beam = beam_parameters['l_beam'] # длина балки
    # h_beam = beam_parameters['h_beam'] # толщина балки
    chi_values = beam_parameters['chi'] # магнитная восприимчивость балки
    func = beam_parameters['func'] # функция для формы изгиба балки
    num_points = beam_parameters['num_points'] # количество точек для разбиения функции
    
    H0 = outer_parameters['H0'] # вертикальная составляющая напряжённости внешнего магнитного поля
    R_ext = outer_parameters['R_ext'] # радиус внешней области
    
    lc = mesh_parameters['lc'] # размер элемента внутри балки
    k = mesh_parameters['koefficient'] # коэффициент перед функцией роста размера элемента от балки к краю
    p = mesh_parameters['degree'] # степень в функции роста размера элемента от балки к краю
    
    class tags:
        space = 0
        sample = 1
    
    vH0 = Constant((0.0, H0))
    os.makedirs('meshes', exist_ok=True)
    mesh, subdom = rect_mesh(file, func, R_ext, length=l_beam, num_points=num_points, change_mesh=0, k=k, p=p, lc_circle=lc)
    # mesh, subdom = circ_mesh(file, 5, 1)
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
    chi = Constant(chi_values)
    F = (a * dx_all + 4 * pi * chi * a * dx_all(tags.sample)
        - 4 * pi * chi * inner(vH0, grad(vpsi)) * dx_all(tags.sample))
    
    solve(F == 0, psi, bcs, form_compiler_parameters=ffc_options)
    
    return psi, assemble(-0.5*chi*inner(vH0-grad(psi), vH0)*dx_all(tags.sample))


def magstat_energy_list(beam_parameters: dict, outer_parameters: dict, mesh_parameters: dict, parametr_list):
    energy_list = []
    file = 'meshes/beam'
    for param in parametr_list:
        def multiply_param(func, param=param):
            def f2(x): return param*func(x)
            return f2
        bp = beam_parameters.copy()
        bp['func'] = multiply_param(beam_parameters['func'])
        energy_list.append(magstat_potencial_solve(bp, outer_parameters, mesh_parameters, file=file+str(round(param, 2)))[1])
    
    return energy_list


def magelastic_energy_list(beam_parameters:dict, outer_parameters:dict, parametr_list):
    l_beam = beam_parameters['l_beam']
    num_points = beam_parameters['num_points']
    H0 = outer_parameters['H0']
    energy_list = []
    for param in parametr_list:
        def multiply_param(func, param=param):
                def f2(x): return param*func(x)
                return f2
        func = multiply_param(beam_parameters['func'])
        x_start = 0.0
        if func(x_start) == func(x_start+l_beam) == func(125): # для случая y=0
            x_coord = l_beam
        else:
            x_list = [x_start]
            for i in range(1, num_points):
                x1 = x_for_len_beam(l_beam/num_points, func, x_list[i-1])
                x_list.append(x1)
            x_coord = x_list[-1] # находим такой икс, что длина ломаной (кривая аппроксимируется прямыми) равна длине балки
        integr_func = lambda x: -9 * (param*H0) ** 2 * x ** 4 / sqrt(1 + 9 * param ** 2 * x ** 4) / l_beam # вид подынтегральной функции для y=ax^3
        value, err = integrate.quad(integr_func, 0.0, x_coord) # расчёт энергии
        energy_list.append(value)
    
    return energy_list


def get_q_value(beam_parameters: dict, outer_parameters: dict, mesh_parameters: dict, 
                parameter_list=np.linspace(0.0, 1.0, 11), save=True, filename='q_data'):
    '''Возвращает значение коэффициента q и записывает в файл в папке result'''
    energy_list = magstat_energy_list(beam_parameters, outer_parameters, mesh_parameters, parameter_list)
    energy_list_shift = [(energ - energy_list[0]) for energ in energy_list] # сдвиг в ноль
    energy_list_elast = magelastic_energy_list(beam_parameters, outer_parameters, parameter_list)
    k1 = least_squares_fit(np.array(energy_list_elast), np.array(energy_list_shift))
    if save:
        os.makedirs('results', exist_ok=True)
        pd.DataFrame({"chi": [beam_parameters['chi']], "q": [round(k1, 3)]}).to_csv(f"results/{filename}.csv")
    return round(k1, 3)


def get_q_list(beam_parameters: dict, outer_parameters: dict, mesh_parameters: dict, chi_list,
               parameter_list=np.linspace(0.0, 1.0, 11), filename='chi_q_data'):
    '''Возвращает список коэффициентов q в зависимости от магнитной восприимчивости'''
    q_list = []
    for chi in chi_list:
        bp = beam_parameters.copy()
        bp['chi'] = chi
        q_list.append(get_q_value(bp, outer_parameters, mesh_parameters, parameter_list, save=False))
    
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