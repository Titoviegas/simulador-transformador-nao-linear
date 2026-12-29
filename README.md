# Simulador Numérico de Transformadores Monofásicos sob Saturação Magnética

Simulador computacional no domínio do tempo desenvolvido para o Trabalho de Conclusão de Curso (TCC) em **Engenharia Elétrica — Universidade Federal de Santa Catarina (UFSC)** (*aprovado com nota 10,0*).

> **Título do TCC:** *Dimensionamento e Modelagem de Transformadores Elétricos Monofásicos Considerando a Saturação Magnética*  
> **Autor:** Tito Bertoni Viegas  
> **Orientador:** Prof. Dr. Jean Vianei Leite

---

## Visão Geral

A não linearidade magnética dos núcleos ferromagnéticos de aço silício influencia diretamente a corrente de excitação, a geração de distorções harmônicas e os transitórios severos de **corrente de *inrush*** na energização de transformadores.

Este projeto implementa uma **aplicação desktop interativa em Python** (com protótipo original em MATLAB em `matlab/`) que resolve as equações diferenciais acopladas de um transformador monofásico pelo método de **Runge-Kutta de 4ª ordem (RK4)**, permitindo comparar três representações analíticas da curva de magnetização anisterética $B \times H$:

1. **Modelo Linear** (sem saturação)
2. **Equação de Fröhlich** ($B = \frac{H}{a + b|H|}$)
3. **Tangente Hiperbólica** ($B = B_{\text{sat}} \tanh\!\left(\frac{\mu_r \mu_0 H}{B_{\text{sat}}}\right)$)

---

## Principais Funcionalidades

* **Interface gráfica interativa (`Tkinter` + `Matplotlib`)** com 4 abas: *Tensão*, *Correntes*, *Magnetização ($B \times H$)* e *Espectro Harmônico (FFT)*.
* **Calibração automática via `scipy.optimize.curve_fit`** ajustando os 3 modelos diretamente a 81 pontos experimentais da curva $B \times H$ do aço silício.
* **Integração numérica RK4 em thread dedicada** para análise de regime transitório (*inrush*), regime permanente ou janela completa sem travar a interface.
* **Controle de fase de chaveamento (`0°` vs `90°`)** e sobretensão para avaliar o pior caso de corrente de *inrush* e robustez numérica dos modelos.
* **Análise espectral (FFT)** da corrente primária até a 10ª harmônica (600 Hz), evidenciando a componente DC e a 2ª harmônica características da energização.
* **Cursor interativo** com interpolação em tempo real dos valores simulados para comparação direta entre os modelos.

---

## Resultados de Exemplo (Transformador de 60 VA — 60 Hz)

### 1. Ajuste da Curva de Magnetização ($B \times H$)
![Curva de Magnetização B x H](docs/curva_magnetizacao_bh.png)

### 2. Corrente Transitória de *Inrush* (Chaveamento em 0°)
![Corrente Transitória de Inrush](docs/corrente_inrush.png)

### 3. Espectro Harmônico da Corrente Primária (FFT)
![Espectro Harmônico FFT](docs/espectro_fft.png)

---

## Como Executar

### Pré-requisitos
* Python 3.10 ou superior (com `tkinter`, incluso na instalação padrão do Python no Windows).

### Instalação e execução

```bash
git clone https://github.com/Titoviegas/simulador-transformador-nao-linear.git
cd simulador-transformador-nao-linear
pip install -r requirements.txt
python simulador_transformador.py
```

### Estrutura do Repositório

```text
simulador-transformador-nao-linear/
├── simulador_transformador.py   # Aplicação principal (GUI + solver RK4 + FFT + curve_fit)
├── matlab/
│   └── trafo_v5.m               # Script de referência desenvolvido em MATLAB
├── docs/
│   ├── curva_magnetizacao_bh.png
│   ├── corrente_inrush.png
│   └── espectro_fft.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## English Summary

Time-domain computational simulator for single-phase electrical transformers under magnetic core saturation, built in Python (`NumPy`, `SciPy`, `Matplotlib`, `Tkinter`) and MATLAB as an Electrical Engineering undergraduate thesis at **UFSC** (grade: 10.0/10.0). Solves coupled nonlinear ODEs via 4th-order Runge-Kutta (RK4) to compare Linear, Fröhlich, and Hyperbolic Tangent magnetization models fitted to experimental silicon-steel $B\text{–}H$ data, analyzing harmonic distortion (FFT) and severe inrush current transients across switching angles and overvoltage conditions.
