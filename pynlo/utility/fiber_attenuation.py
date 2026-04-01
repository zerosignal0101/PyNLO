# -*- coding: utf-8 -*-
"""
光纤衰减系数计算（超宽谱）

"""

__all__ = ["calc_fiber_attenuation", "dbkm_to_power_npm"]

import numpy as np


def dbkm_to_power_npm(alpha_dbkm):
    """
    将 dB/km 转换为 Np/m

    Parameters
    ----------
    alpha_dbkm : float or array_like
        衰减系数 [dB/km]

    Returns
    -------
    alpha_npm : float or ndarray
        衰减系数 [Np/m]
    """
    return alpha_dbkm / (10 * np.log10(np.exp(1)) * 1000)


def calc_fiber_attenuation(lambdas, fiber_type='ssmf'):
    """
    计算光纤衰减系数 [Np/m]

    Parameters
    ----------
    lambdas : array_like
        波长数组 [m]
    fiber_type : str
        光纤类型，可选:
        - 'ssmf': 标准单模光纤（默认）
        - 'dsf': 色散位移光纤
        - 'nzdsf': 非零色散位移光纤

    Returns
    -------
    alpha_array : ndarray
        衰减系数 [Np/m]

    Notes
    -----
    SSMF 参考参数（针对 C+L 波段）:
        alpha_2 = 3.7685e-6
        alpha_1 = -7.3764e-5
        alpha_0 = 0.162
    """
    lambda_nm = np.asarray(lambdas) * 1e9
    lambda_0 = 1550.0  # 参考波长

    if fiber_type == 'ssmf':
        # SSMF 二次拟合系数
        alpha_2 = 3.7685e-6
        alpha_1 = -7.3764e-5
        alpha_0 = 0.162
    elif fiber_type == 'dsf':
        # DSF（色散位移光纤，约 1550nm 处最小）
        alpha_2 = 2.0e-6
        alpha_1 = -4.0e-5
        alpha_0 = 0.25
    elif fiber_type == 'nzdsf':
        # NZ-DSF（非零色散位移光纤）
        alpha_2 = 4.0e-6
        alpha_1 = -8.0e-5
        alpha_0 = 0.22
    else:
        raise ValueError(f"Unknown fiber type: {fiber_type}")

    # 计算衰减 [dB/km]
    alpha_dbkm = alpha_2 * (lambda_nm - lambda_0)**2 + alpha_1 * (lambda_nm - lambda_0) + alpha_0

    # 转换为 [Np/m]
    return dbkm_to_power_npm(alpha_dbkm)