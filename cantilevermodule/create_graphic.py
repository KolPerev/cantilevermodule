import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
import numpy as np
import os
from datetime import datetime
from numpy.polynomial import Chebyshev

matplotlib.rcParams['text.usetex'] = True
#matplotlib.rcParams['text.latex.unicode'] = True
matplotlib.rcParams['font.size'] = 18
matplotlib.rcParams['font.family'] = "Times New Roman"
matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

def chi_q_curve(filename='chi_q_data', draw_polinom=False):
    '''Отрисовывает график зависимости q от chi и проводит многочлен через эти точки'''
    chi_q_df = pd.read_csv(f'results/{filename}.csv')
    x = np.linspace(chi_q_df.chi[0], chi_q_df.chi[len(chi_q_df.chi)-1], 201)
    plt.plot(chi_q_df.chi, chi_q_df.q, "-o", c="k", lw=3)
    
    if draw_polinom:
        polinom = Chebyshev.fit(chi_q_df.chi, chi_q_df.q, deg=3)
        y = polinom(x) 
        plt.plot(x, y, c="b")
        print(polinom)
        
    plt.figtext(0.91, 0.14, r"$\chi$", )
    plt.figtext(0.14, 0.90, r"$q$",)
    plt.grid()
    
    os.makedirs('graphics', exist_ok=True)
    time = datetime.now().strftime(r"%d-%m-%Y %H-%M-%S")
    plt.savefig(f"graphics/chi_q_data {time}.png", dpi=300)
    # plt.show()