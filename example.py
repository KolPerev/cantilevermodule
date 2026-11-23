import cantilevermodule as cm

beam = {'chi': 0.2, 'l_beam': 5, 'h_beam': 0.5, 'func': lambda x: x**3, 'num_points': 100}
outer = {'H0': 2, 'R_ext': beam['l_beam']*10}
mesh = {'lc': 0.2, 'koefficient': 0.2, 'degree': 1.0} # пока не работает
# q = cm.get_q_value(beam, outer, mesh)
# print(q)
chi_list = [0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 5.0, 6.0]
cm.get_q_list(beam, outer, mesh, chi_list)
cm.chi_q_curve()