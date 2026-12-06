import cantilevermodule as cm
import numpy as np

param_list = [0.5, 1.0]
q_list = []
for p in param_list:
    q = cm.get_q_value(h_beam=p) # можно изменять любые параметры (кроме функции  изгиба)
    q_list.append(q)
print(q_list)

# chi_list = [round(x, 2) for x in np.arange(0.01, 1.01, 0.01)]
# cm.get_q_list([0.6, 0.7, 1.0], filename='1', num_points=8)
# cm.chi_q_curve(filename='1')