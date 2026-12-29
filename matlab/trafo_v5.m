function trafo_v5()
    % =========================================================================
    % SIMULADOR - TRANSFORMADOR MONOFÁSICO (TCC)
    % =========================================================================

    clear; close all; clc;

    %% 1. DADOS DE REFERÊNCIA (EXPERIMENTAIS)
    RAW_DATA = [
        0, 0; 0.342, 10; 0.9035, 20; 1.3625, 30; 1.4807, 40; 1.5418, 50;
        1.5813, 60; 1.6104, 70; 1.6316, 80; 1.6477, 90; 1.661, 100; 1.6727, 110;
        1.682, 120; 1.6912, 130; 1.6983, 140; 1.7057, 150; 1.7118, 160; 1.716, 170;
        1.7207, 180; 1.7262, 190; 1.7297, 200; 1.7339, 210; 1.7376, 220; 1.7416, 230;
        1.7455, 240; 1.7479, 250; 1.7507, 260; 1.7549, 270; 1.7558, 280; 1.7596, 290;
        1.7626, 300; 1.7639, 310; 1.7664, 320; 1.7684, 330; 1.7707, 340; 1.7732, 350;
        1.7758, 360; 1.7771, 370; 1.779, 380; 1.7809, 390; 1.7834, 400; 1.7843, 410;
        1.7874, 420; 1.7873, 430; 1.7902, 440; 1.7912, 450; 1.7939, 460; 1.7943, 470;
        1.7958, 480; 1.7971, 490; 1.7997, 500; 1.8005, 510; 1.8021, 520; 1.8038, 530;
        1.8046, 540; 1.8058, 550; 1.8076, 560; 1.8092, 570; 1.8103, 580; 1.8106, 590;
        1.8125, 600; 1.8138, 610; 1.8144, 620; 1.8154, 630; 1.8171, 640; 1.8189, 650;
        1.819, 660; 1.8202, 670; 1.822, 680; 1.8224, 690; 1.8239, 700; 1.8248, 710;
        1.8256, 720; 1.8275, 730; 1.8277, 740; 1.8292, 750; 1.8302, 760; 1.8318, 770;
        1.8317, 780; 1.8333, 790; 1.8339, 800
    ];
    B_data = RAW_DATA(:, 1);
    H_data = RAW_DATA(:, 2);
    mu0 = 4 * pi * 1e-7;

    %% 2. AJUSTE DE CURVAS (CURVE FITTING)
    disp('Calibrando Modelos...');
    options = optimset('Display','off', 'MaxFunEvals', 2000, 'MaxIter', 2000);

    % Linear
    idx_lin = H_data <= 25;
    H_lin = H_data(idx_lin); B_lin = B_data(idx_lin);
    cost_lin = @(mur) sum((mur * mu0 * H_lin - B_lin).^2);
    mur_lin = fminsearch(cost_lin, 5000, options);

    % Fröhlich
    cost_fro = @(p) sum((H_data ./ (p(1) + p(2)*H_data) - B_data).^2);
    p_fro = fminsearch(cost_fro, [1/(5000*mu0), 1/1.8], options);
    mur_fro = 1.0 / (p_fro(1) * mu0);
    Bsat_fro = 1.0 / p_fro(2);

    % Tangente Hiperbólica
    cost_tanh = @(p) sum((p(2) * tanh((p(1)*mu0*H_data)/p(2)) - B_data).^2);
    p_tanh = fminsearch(cost_tanh, [5000, 1.8], options);
    mur_hip = p_tanh(1);
    Bsat_hip = p_tanh(2);

    fprintf('-> Linear: mur = %.0f\n', mur_lin);
    fprintf('-> Fröhlich: mur = %.0f | Bsat = %.3f T\n', mur_fro, Bsat_fro);
    fprintf('-> Tg Hiperbólica: mur = %.0f | Bsat = %.3f T\n', mur_hip, Bsat_hip);

    %% 3. PARÂMETROS DO CIRCUITO
    R1 = 9.94; R2 = 0.29;
    L1 = 0.0214; L2 = 0.00077;
    N1 = 578; N2 = 110;
    Rcarga = 10000;
    S = 0.00075; lm = 0.195;

    Vpico = 179.6; 
    f = 60.0; 
    dt = 1e-7; 
    ciclos = 20;

    % Seleção de Onda: 'cos' (Regime - 90°) ou 'sin' (Inrush - 0°)
    tipo_onda = 'cos'; 

    t = 0:dt:(ciclos/f);
    if strcmp(tipo_onda, 'sin')
        e1 = Vpico * sin(2*pi*f*t);
    else
        e1 = Vpico * cos(2*pi*f*t);
    end

    %% 4. SOLUÇÃO NUMÉRICA (RK4)
    disp('Rodando Simulação Numérica (RK4)...');

    % Parâmetros empacotados para envio às funções
    params = struct('R1',R1, 'R2',R2, 'L1',L1, 'L2',L2, 'N1',N1, 'N2',N2, ...
                    'Rcarga',Rcarga, 'S',S, 'lm',lm, 'mu0',mu0, ...
                    'mur_lin',mur_lin, 'mur_fro',mur_fro, 'Bsat_fro',Bsat_fro, ...
                    'mur_hip',mur_hip, 'Bsat_hip',Bsat_hip);

    [i1_lin, ~, B_lin_sim, H_lin_sim] = run_rk4('linear', t, e1, dt, params);
    [i1_fro, ~, B_fro_sim, H_fro_sim] = run_rk4('frolich', t, e1, dt, params);
    [i1_hip, ~, B_hip_sim, H_hip_sim] = run_rk4('tghip', t, e1, dt, params);

    %% 5. CÁLCULO DA FFT
    [f_lin, fft_lin] = calcular_fft(i1_lin, dt);
    [f_fro, fft_fro] = calcular_fft(i1_fro, dt);
    [f_hip, fft_hip] = calcular_fft(i1_hip, dt);

    %% 6. PLOTAGEM DOS RESULTADOS
    disp('Gerando Gráficos...');
    figure('Name', 'Simulador TCC - MATLAB', 'NumberTitle', 'off', 'Position', [100 100 1200 800], 'Color', 'w');

    % Recorte de tempo (Transiente - Primeiros 5 ciclos)
    visiveis = 5 * (1/f);
    idx_plot = t <= visiveis;
    t_plot = t(idx_plot) * 1000; % ms

    cor_azul  = [0.3 0.65 1.0]; 
    cor_verm  = [1.0 0.0 0.0];  
    cor_verde = [0.0 0.7 0.0];  

    % --- Subplot 1: Tensão ---
    subplot(2, 2, 1);
    plot(t_plot, e1(idx_plot), 'k', 'LineWidth', 1);
    title('Tensão de Entrada'); ylabel('Tensão (V)'); xlabel('Tempo (ms)');
    grid on; xlim([0, max(t_plot)]);

    % --- Subplot 2: Correntes ---
    subplot(2, 2, 2);
    hold on;
    plot(t_plot, i1_lin(idx_plot), 'Color', cor_azul, 'LineWidth', 1.2, 'DisplayName', 'Lin');
    plot(t_plot, i1_fro(idx_plot), 'Color', cor_verm, 'LineWidth', 1.2, 'DisplayName', 'Fro');
    plot(t_plot, i1_hip(idx_plot), 'Color', cor_verde, 'LineWidth', 1.2, 'DisplayName', 'TgHyp');
    title('Correntes no Primário (I1)'); ylabel('Corrente (A)'); xlabel('Tempo (ms)');
    grid on; legend('Location', 'northeast'); xlim([0, max(t_plot)]);

    % --- Subplot 3: Magnetização BxH ---
    subplot(2, 2, 3);
    hold on;
    plot(H_data, B_data, 'kx', 'MarkerSize', 4, 'DisplayName', 'Exp.');
    plot(H_lin_sim(idx_plot), B_lin_sim(idx_plot), 'Color', cor_azul, 'LineWidth', 1.2, 'DisplayName', 'Lin');
    plot(H_fro_sim(idx_plot), B_fro_sim(idx_plot), 'Color', cor_verm, 'LineWidth', 1.5, 'DisplayName', 'Fro');
    plot(H_hip_sim(idx_plot), B_hip_sim(idx_plot), 'Color', cor_verde, 'LineWidth', 1.2, 'DisplayName', 'TgHyp');
    title('Magnetização'); ylabel('Indução B (T)'); xlabel('Campo H (A/m)');
    grid on; legend('Location', 'southeast');

    % --- Subplot 4: FFT ---
    subplot(2, 2, 4);
    hold on;
    max_f = 600;
    harmonics = 0:f:max_f;

    plotar_fft(f_lin, fft_lin, harmonics, cor_azul, -4);
    plotar_fft(f_fro, fft_fro, harmonics, cor_verm,  0);
    plotar_fft(f_hip, fft_hip, harmonics, cor_verde, 4);

    title('Espectro de Frequência (I1)'); ylabel('Amplitude (A)'); xlabel('Frequência (Hz)');

    set(gca, 'XTick', harmonics);
    labels = cellstr(num2str(harmonics')); 
    labels{1} = 'DC';
    set(gca, 'XTickLabel', labels);

    xlim([-10, max_f+10]);
    grid on;

    disp('Finalizado com Sucesso!');
    
end

%% ================= FUNÇÕES LOCAIS ================= %%

function [i1, i2, B_calc, H_calc] = run_rk4(model_type, t, e1, dt, p)
    num_passos = length(t);
    i1 = zeros(1, num_passos);
    i2 = zeros(1, num_passos);
    phi = zeros(1, num_passos);
    
    for k = 1:(num_passos-1)
        v_now = e1(k);
        io1 = i1(k); io2 = i2(k); pho = phi(k);
        
        [k1a, k1b, k1c] = calc_derivs(io1, io2, pho, v_now, model_type, p);
        [k2a, k2b, k2c] = calc_derivs(io1 + 0.5*dt*k1a, io2 + 0.5*dt*k1b, pho + 0.5*dt*k1c, v_now, model_type, p);
        [k3a, k3b, k3c] = calc_derivs(io1 + 0.5*dt*k2a, io2 + 0.5*dt*k2b, pho + 0.5*dt*k2c, v_now, model_type, p);
        [k4a, k4b, k4c] = calc_derivs(io1 + dt*k3a, io2 + dt*k3b, pho + dt*k3c, v_now, model_type, p);
        
        i1(k+1) = io1 + (dt/6.0)*(k1a + 2*k2a + 2*k3a + k4a);
        i2(k+1) = io2 + (dt/6.0)*(k1b + 2*k2b + 2*k3b + k4b);
        phi(k+1) = pho + (dt/6.0)*(k1c + 2*k2c + 2*k3c + k4c);
    end
    
    H_calc = (p.N1*i1 - p.N2*i2) / p.lm;
    B_calc = phi / p.S;
end

function [di1, di2, dphi] = calc_derivs(i1_v, i2_v, phi_v, v_fonte, model_type, p)
    clamp = 0.999;
    B_val = phi_v / p.S;
    
    if strcmp(model_type, 'frolich')
        limit = p.Bsat_fro * clamp; 
        if abs(B_val) >= limit, B_val = sign(B_val) * limit; end                        
        den = (1.0 - (1.0/p.Bsat_fro) * abs(B_val));
        if den < 1e-9, den = 1e-9; end
        dh = (1.0 / (p.mur_fro * p.mu0)) / (den * den);
        R_din = (p.lm / p.S) * dh;
        
    elseif strcmp(model_type, 'linear')
        R_din = p.lm / (p.mur_lin * p.mu0 * p.S);
        
    elseif strcmp(model_type, 'tghip')
        limit = p.Bsat_hip * clamp;
        if abs(B_val) >= limit, B_val = sign(B_val) * limit; end        
        ratio = (B_val / p.Bsat_hip)^2;
        denom = (p.mur_hip * p.mu0) * (1.0 - ratio);
        if denom < 1e-9, denom = 1e-9; end                    
        dh = 1.0 / denom;
        R_din = (p.lm / p.S) * dh;
    end
    
    u1 = v_fonte - p.R1 * i1_v;
    u2 = -(p.Rcarga + p.R2) * i2_v;
    
    tA = p.N1 / p.L1;
    tB = p.N2 / p.L2;
    
    num = (tA * u1) - (tB * u2); 
    den = (tA * p.N1) + (tB * p.N2) + R_din;
    dphi = num / den;
    
    di1 = (u1 - p.N1 * dphi) / p.L1;
    di2 = (u2 + p.N2 * dphi) / p.L2;
end

function [xf, mag] = calcular_fft(sinal, dt)
    N = length(sinal);
    if N > 200000
        fac = floor(N / 200000);
        sinal = sinal(1:fac:end);
        dt = dt * fac;
        N = length(sinal);
    end
    yf = fft(sinal);
    fs = 1/dt;
    xf = (0:(N/2-1)) * (fs/N);
    mag = (2.0/N) * abs(yf(1:N/2));
    mag(1) = mag(1) / 2.0; 
end

function plotar_fft(f_vec, mag_vec, harmonics, color, shift)
    num_harmonics = length(harmonics);
    vx = zeros(1, num_harmonics); 
    vy = zeros(1, num_harmonics);
    count = 0; 
    
    for h = harmonics
        [~, idx] = min(abs(f_vec - h));
        if f_vec(idx) <= h+1 && f_vec(idx) >= h-1
            count = count + 1;
            vx(count) = f_vec(idx);
            vy(count) = mag_vec(idx);
        end
    end
    
    vx = vx(1:count);
    vy = vy(1:count);
    vx_shifted = vx + shift;
    
    for i = 1:count
        plot([vx_shifted(i) vx_shifted(i)], [0 vy(i)], 'Color', color, 'LineWidth', 2, 'HandleVisibility','off');
    end
    plot(vx_shifted, vy, 'o', 'Color', color, 'MarkerFaceColor', color, 'MarkerSize', 4, 'HandleVisibility','off');
end