# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。


# def print_hi(name):
#     # 在下面的代码行中使用断点来调试脚本。
#     print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。
#
#
# # 按装订区域中的绿色按钮以运行脚本。
# if __name__ == '__main__':
#     print_hi('PyCharm')

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ================== 电解槽基类 ==================
class Electrolyzer:
    """电解槽基类，提供通用接口"""

    def __init__(self, area=0.5, N_cells=20, T=343, P=1.0):
        self.A = area
        self.N = N_cells
        self.T = T
        self.P = P
        self.F = 96485
        self.R = 8.314

    def reversible_voltage(self):
        """可逆电压，考虑温度和压力"""
        E_rev0 = 1.23
        dE_dT = -0.000845
        E_rev_T = E_rev0 + dE_dT * (self.T - 298.15)
        E_rev = E_rev_T + (self.R * self.T) / (2 * self.F) * np.log(self.P / 1.0)
        return E_rev

    def faraday_efficiency(self, j):
        """法拉第效率，子类可覆盖"""
        return 0.95  # 默认值

    def polarization(self, j):
        """极化曲线，子类必须实现"""
        raise NotImplementedError

    def hydrogen_production(self, j):
        I = j * 1000 * self.A
        eff_f = self.faraday_efficiency(j)
        n_H2 = (I * self.N * eff_f) / (2 * self.F)
        V_H2 = n_H2 * 3600 * 0.022414
        return n_H2, V_H2

    def power_consumption(self, j):
        V_cell = self.polarization(j)
        I = j * 1000 * self.A
        return I * V_cell * self.N / 1000  # kW

    def energy_efficiency(self, j):
        LHV = 241.8  # kJ/mol
        n_H2, _ = self.hydrogen_production(j)
        P_elec = self.power_consumption(j)
        if P_elec > 0:
            return (n_H2 * LHV) / P_elec
        return 0


# ================== 碱性电解槽（与之前一致） ==================
class AlkalineElectrolyzer(Electrolyzer):
    def __init__(self, area=0.5, N_cells=20, T=343, P=1.0):
        super().__init__(area, N_cells, T, P)
        self.r = 0.0003  # 欧姆电阻 Ω·m²
        self.s = 0.185  # 活化系数
        self.t = 0.03  # 浓度系数
        self.j0 = 0.001  # 交换电流密度 kA/m²

    def faraday_efficiency(self, j):
        # 小电流效率低，大电流接近0.99
        eff = 1 - 0.02 * np.exp(-j / 0.01)
        return np.clip(eff, 0.85, 0.99)

    def polarization(self, j):
        E_rev = self.reversible_voltage()
        if j <= 0:
            eta_act = 0
        else:
            eta_act = self.s * np.log((j + 1e-6) / self.j0 + 1)
        eta_ohm = self.r * j * 1000
        eta_conc = self.t * np.exp(8 * j) if j > 0.1 else 0
        return E_rev + eta_act + eta_ohm + eta_conc


# ================== PEM电解槽（不同参数） ==================
class PEMElectrolyzer(Electrolyzer):
    def __init__(self, area=0.5, N_cells=20, T=353, P=1.0):
        super().__init__(area, N_cells, T, P)
        self.r = 0.0002  # 欧姆电阻更低
        self.s = 0.12  # 活化系数更小（催化活性高）
        self.t = 0.01  # 浓度系数更小
        self.j0 = 0.005  # 交换电流密度更高

    def faraday_efficiency(self, j):
        # PEM法拉第效率通常更高
        eff = 1 - 0.01 * np.exp(-j / 0.02)
        return np.clip(eff, 0.92, 0.99)

    def polarization(self, j):
        E_rev = self.reversible_voltage()
        if j <= 0:
            eta_act = 0
        else:
            eta_act = self.s * np.log((j + 1e-6) / self.j0 + 1)
        eta_ohm = self.r * j * 1000
        eta_conc = self.t * np.exp(6 * j) if j > 0.2 else 0
        return E_rev + eta_act + eta_ohm + eta_conc


# ================== 辅助函数：绘制对比图 ==================
def compare_pressures():
    """不同压力下的性能对比（固定温度343K）"""
    pressures = [1, 10, 30]  # bar
    j_list = np.linspace(0.05, 0.5, 30)
    colors = ['blue', 'green', 'red']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for P, color in zip(pressures, colors):
        elec = AlkalineElectrolyzer(area=0.5, N_cells=20, T=343, P=P)
        V = [elec.polarization(j) for j in j_list]
        eff = [elec.energy_efficiency(j) for j in j_list]
        axes[0].plot(j_list, V, color=color, label=f'{P} bar')
        axes[1].plot(j_list, np.array(eff) * 100, color=color, label=f'{P} bar')

    axes[0].set_xlabel('电流密度 (kA/m²)')
    axes[0].set_ylabel('电池电压 (V)')
    axes[0].set_title('不同压力下的极化曲线')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_xlabel('电流密度 (kA/m²)')
    axes[1].set_ylabel('能量效率 (%)')
    axes[1].set_title('不同压力下的能量效率')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('pressure_comparison.png', dpi=300)
    plt.show()
    print("压力对比图已保存：pressure_comparison.png")


def compare_technologies():
    """碱性 vs PEM 对比"""
    j_list = np.linspace(0.05, 0.5, 30)
    alkaline = AlkalineElectrolyzer(area=0.5, N_cells=20, T=343, P=1)
    pem = PEMElectrolyzer(area=0.5, N_cells=20, T=353, P=1)  # PEM通常高温运行

    V_alk = [alkaline.polarization(j) for j in j_list]
    V_pem = [pem.polarization(j) for j in j_list]
    eff_alk = [alkaline.energy_efficiency(j) * 100 for j in j_list]
    eff_pem = [pem.energy_efficiency(j) * 100 for j in j_list]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(j_list, V_alk, 'b-', label='碱性电解槽')
    axes[0].plot(j_list, V_pem, 'r--', label='PEM电解槽')
    axes[0].set_xlabel('电流密度 (kA/m²)')
    axes[0].set_ylabel('电池电压 (V)')
    axes[0].set_title('不同电解槽类型极化曲线对比')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(j_list, eff_alk, 'b-', label='碱性电解槽')
    axes[1].plot(j_list, eff_pem, 'r--', label='PEM电解槽')
    axes[1].set_xlabel('电流密度 (kA/m²)')
    axes[1].set_ylabel('能量效率 (%)')
    axes[1].set_title('不同电解槽类型效率对比')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('technology_comparison.png', dpi=300)
    plt.show()
    print("技术对比图已保存：technology_comparison.png")


# ================== 氢储能系统24小时动态仿真 ==================
def system_dynamic_simulation():
    """模拟一天内风光发电、负荷、制氢、储氢、燃料电池发电"""
    # 时间设置（小时）
    hours = np.arange(0, 24, 1)

    # 模拟数据：光伏发电（白天有，夜晚无），风电（随机波动），负荷（早晚高峰）
    np.random.seed(42)
    pv = np.maximum(0, 0.8 * np.sin(np.pi * (hours - 6) / 12))  # 6-18点有光
    pv = pv * 500  # 最大500 kW
    wind = 300 + 150 * np.sin(2 * np.pi * hours / 24) + 50 * np.random.randn(24)
    wind = np.maximum(0, wind)  # 最小0
    renewable = pv + wind  # 总可再生能源功率 kW

    # 负荷曲线（早晚高峰）
    load = 400 + 100 * np.sin(np.pi * (hours - 8) / 12) + 80 * np.sin(np.pi * (hours - 18) / 6)
    load = np.maximum(200, load)

    # 电解槽参数（碱性，额定功率150 kW，对应电流密度约0.3 kA/m²）
    elec = AlkalineElectrolyzer(area=0.5, N_cells=20, T=343, P=1)
    j_nom = 0.3  # kA/m²
    P_elec_nom = elec.power_consumption(j_nom)  # 约133 kW
    H2_rate_nom, _ = elec.hydrogen_production(j_nom)  # mol/s
    H2_rate_nom_kg_per_h = H2_rate_nom * 3600 * 0.002016  # kg/h (H2摩尔质量2.016 g/mol)

    # 燃料电池参数（额定功率100 kW，效率50%）
    FC_nom_power = 100  # kW
    FC_efficiency = 0.5  # 电效率
    # 氢气消耗率：kg/h = 功率(kW) / (LHV_kJ_per_kg * 效率/3600)
    LHV_H2_kJ_per_kg = 120.0  # MJ/kg = 120000 kJ/kg，但常用120 MJ/kg
    H2_consumption_rate_kg_per_kW = 3600 / (LHV_H2_kJ_per_kg * 1000 * FC_efficiency)  # kg/h per kW
    # 简化：每kW电功率需氢0.06 kg/h（经验值）
    H2_consume_kg_per_kW = 0.06  # kg/h per kW

    # 储氢罐参数（容量500 kg，初始存200 kg）
    H2_storage_max = 500  # kg
    H2_storage = 200  # kg 初始

    # 系统运行策略：当可再生能源>负荷时，多余电给电解槽制氢（不超过电解槽额定功率）
    # 当可再生能源<负荷时，优先用蓄电池？这里简化：用燃料电池补充，但燃料电池功率不超过额定且储氢足够
    # 同时允许从电网购电（电价峰谷，但为简化，先不考虑购电）

    records = []
    for i, hour in enumerate(hours):
        P_renew = renewable[i]
        P_load = load[i]
        delta = P_renew - P_load  # 盈余为正，缺额为负

        # 电解槽制氢功率（只能制氢，不能反向）
        P_elec = 0
        H2_prod_kg = 0
        if delta > 0:
            # 多余电力可用于制氢，但不超过电解槽额定功率
            P_elec = min(delta, P_elec_nom)
            # 计算产氢量 kg/h
            _, H2_rate_Nm3 = elec.hydrogen_production(j_nom * (P_elec / P_elec_nom))
            # 转换为 kg/h: 1 Nm³ H2 = 0.0899 kg (约)
            H2_prod_kg = H2_rate_Nm3 * 0.0899
            # 更新储氢
            H2_storage += H2_prod_kg
            # 剩余未被制氢利用的电力视为弃电
            curtailed = delta - P_elec
        else:
            curtailed = 0
            # 缺额由燃料电池补充
            P_fc = min(-delta, FC_nom_power)
            # 消耗氢气
            H2_consume_kg = P_fc * H2_consume_kg_per_kW
            if H2_storage >= H2_consume_kg:
                H2_storage -= H2_consume_kg
                H2_consume_actual = H2_consume_kg
                unmet_load = 0
            else:
                # 氢气不够，部分负荷无法满足
                H2_consume_actual = H2_storage
                P_fc = H2_consume_actual / H2_consume_kg_per_kW
                H2_storage = 0
                unmet_load = -delta - P_fc
            H2_prod_kg = 0
            P_elec = 0

        # 记录数据
        records.append({
            '小时': hour,
            '可再生能源功率(kW)': P_renew,
            '负荷功率(kW)': P_load,
            '电解槽功率(kW)': P_elec,
            '产氢量(kg/h)': H2_prod_kg,
            '燃料电池功率(kW)': P_fc if delta < 0 else 0,
            '储氢量(kg)': H2_storage,
            '弃电功率(kW)': curtailed,
            '缺电功率(kW)': unmet_load if delta < 0 else 0
        })

    df = pd.DataFrame(records)
    # 保存CSV
    df.to_csv('dynamic_simulation_results.csv', index=False, encoding='utf-8-sig')

    # 绘图
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    # 图1：功率平衡
    axes[0].plot(df['小时'], df['可再生能源功率(kW)'], 'g-', label='可再生能源发电')
    axes[0].plot(df['小时'], df['负荷功率(kW)'], 'r-', label='负荷')
    axes[0].fill_between(df['小时'], df['可再生能源功率(kW)'], df['负荷功率(kW)'],
                         where=(df['可再生能源功率(kW)'] > df['负荷功率(kW)']),
                         color='green', alpha=0.3, label='余电制氢')
    axes[0].fill_between(df['小时'], df['可再生能源功率(kW)'], df['负荷功率(kW)'],
                         where=(df['可再生能源功率(kW)'] < df['负荷功率(kW)']),
                         color='red', alpha=0.3, label='燃料电池补充')
    axes[0].set_ylabel('功率 (kW)')
    axes[0].set_title('24小时功率平衡动态仿真')
    axes[0].legend()
    axes[0].grid(True)

    # 图2：储氢量变化
    axes[1].plot(df['小时'], df['储氢量(kg)'], 'b-o', markersize=4)
    axes[1].axhline(y=H2_storage_max, color='r', linestyle='--', label='最大容量')
    axes[1].set_ylabel('储氢量 (kg)')
    axes[1].set_title('储氢罐氢气量变化')
    axes[1].legend()
    axes[1].grid(True)

    # 图3：弃电与缺电
    axes[2].plot(df['小时'], df['弃电功率(kW)'], 'orange', label='弃电功率')
    axes[2].plot(df['小时'], df['缺电功率(kW)'], 'purple', label='缺电功率')
    axes[2].set_xlabel('时间 (小时)')
    axes[2].set_ylabel('功率 (kW)')
    axes[2].set_title('弃电与缺电情况')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig('dynamic_simulation.png', dpi=300)
    plt.show()

    # 输出统计指标
    total_renew = df['可再生能源功率(kW)'].sum()
    total_load = df['负荷功率(kW)'].sum()
    total_curtailed = df['弃电功率(kW)'].sum()
    total_unmet = df['缺电功率(kW)'].sum()
    renewable_utilization = (total_renew - total_curtailed) / total_renew * 100
    load_satisfaction = (total_load - total_unmet) / total_load * 100

    print("\n=== 氢储能系统24小时动态仿真统计 ===")
    print(f"总可再生能源发电量: {total_renew:.1f} kWh")
    print(f"总负荷需求: {total_load:.1f} kWh")
    print(f"总弃电量: {total_curtailed:.1f} kWh")
    print(f"总缺电量: {total_unmet:.1f} kWh")
    print(f"可再生能源利用率: {renewable_utilization:.1f}%")
    print(f"负荷满足率: {load_satisfaction:.1f}%")
    print("仿真结果已保存至 dynamic_simulation_results.csv")

    return df


# ================== 主程序 ==================
def main():
    print("=" * 60)
    print("氢储能综合虚拟实验（扩展版）")
    print("包含：压力对比、技术对比、24小时动态仿真")
    print("=" * 60)

    # 1. 不同压力对比
    print("\n1. 正在生成不同压力下的性能对比图...")
    compare_pressures()

    # 2. 碱性 vs PEM 对比
    print("\n2. 正在生成电解槽技术对比图...")
    compare_technologies()

    # 3. 24小时动态仿真
    print("\n3. 正在运行24小时氢储能系统动态仿真...")
    df = system_dynamic_simulation()

    print("\n所有实验完成！生成的文件：")
    print("  - pressure_comparison.png")
    print("  - technology_comparison.png")
    print("  - dynamic_simulation.png")
    print("  - dynamic_simulation_results.csv")
    print("\n您可以将这些图表和数据用于论文第3章或新增第4章。")


if __name__ == "__main__":
    main()