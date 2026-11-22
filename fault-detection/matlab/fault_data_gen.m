%% fault_data_gen.m
% Generates the labelled fault dataset from fault_model.slx (made by build_feeder.m).
%
% How to run:
%   1. TEST_MODE = true  -> 1 run per class (~1 min). Check the plot: each
%      fault class should show a jump in the faulted phase currents at the
%      dashed line, and NONE should show no change.
%   2. TEST_MODE = false, SCENARIO = 'train'     -> main dataset  (data/train_*.mat)
%   3. TEST_MODE = false, SCENARIO = 'newfeeder' -> never-seen test feeder
%                                                  (data/newfeeder_*.mat)
% One file per class, so each is small enough to drag into GitHub.
%
% Each run saves 1 cycle before + 2 cycles after the fault (1000 samples at
% 20 kHz) of Va Vb Vc Ia Ib Ic. The windows for the CNN are cut in Python.

clear; clc;

%% ---- Settings ----------------------------------------------------------
TEST_MODE = true;
SCENARIO  = 'train';            % 'train' or 'newfeeder'

model    = 'fault_model';
faultBlk = [model '/Fault'];

switch SCENARIO
    case 'train'                % the feeder from the proposal
        L_total = 20;           % km
        P_nom = 5e6;   Q_nom = 1.5e6;
        N_PER_CLASS = 300;
        seed = 1;
    case 'newfeeder'            % different feeder, only used for final testing
        L_total = 30;           % longer line
        P_nom = 3.5e6; Q_nom = 1.5e6;   % lighter load, lower power factor
        N_PER_CLASS = 50;
        seed = 2;
    otherwise
        error('SCENARIO must be ''train'' or ''newfeeder''');
end
outTag = SCENARIO;                   % files are saved as data/<outTag>_<class>.mat
if TEST_MODE
    N_PER_CLASS = 1;
    outTag = 'test';
end
outDir = fullfile(pwd, 'data');     % full path: exist('data','dir') can match other folders on the MATLAB path
if ~isfolder(outDir), mkdir(outDir); end

f0       = 60;          % Hz
Tcyc     = 1/f0;        % one cycle (s)
t_nom    = 0.1;         % earliest fault time (s)
StopTime = 0.2;         % s
Rf_min = 0.01; Rf_max = 500;   % fault resistance range (ohm), log-uniform

% name, [A B C] faulted, ground involved
classes = { ...
    'AG',  [1 0 0], 1;  'BG',  [0 1 0], 1;  'CG',  [0 0 1], 1; ...
    'AB',  [1 1 0], 0;  'BC',  [0 1 1], 0;  'CA',  [1 0 1], 0; ...
    'ABG', [1 1 0], 1;  'BCG', [0 1 1], 1;  'CAG', [1 0 1], 1; ...
    'ABC', [1 1 1], 0;  'NONE',[0 0 0], 0};
classNames = classes(:,1);
onoff = {'off','on'};
metaNames = {'d_km','R_f_ohm','t_fault_s','P_load_W','Q_load_var','L_total_km','fault_idx'};

rng(seed);
load_system(model);

%% ---- Main loop -----------------------------------------------------------
X = {}; y = []; meta = []; nFail = 0;
nTotal = size(classes,1) * N_PER_CLASS;
tStart = tic;

for c = 1:size(classes,1)
    phases = classes{c,2};
    gnd    = classes{c,3};
    isNone = strcmp(classes{c,1}, 'NONE');

    % Phase tick-boxes can't take variables, so set them per class.
    % NONE: keep a fault configured but start it after the simulation ends.
    if isNone
        set_param(faultBlk, 'FaultA','on', 'FaultB','off', 'FaultC','off', 'GroundFault','on');
    else
        set_param(faultBlk, 'FaultA', onoff{phases(1)+1}, ...
                            'FaultB', onoff{phases(2)+1}, ...
                            'FaultC', onoff{phases(3)+1}, ...
                            'GroundFault', onoff{gnd+1});
    end

    for n = 1:N_PER_CLASS
        % Random operating point (these names are read by the model blocks)
        d       = 1 + rand*(L_total - 2);                                 % fault location (km)
        L1      = d;
        L2      = L_total - d;
        R_f     = 10^(log10(Rf_min) + rand*(log10(Rf_max) - log10(Rf_min)));
        if TEST_MODE, R_f = 1; end                                        % obvious faults for the check plot
        scale   = 0.7 + 0.6*rand;                                         % load +/-30%
        P_load  = P_nom*scale;
        Q_load  = Q_nom*scale;
        t_ref   = t_nom + rand*Tcyc;                                      % random point on the wave
        if isNone
            t_fault = StopTime + 1;
        else
            t_fault = t_ref;
        end

        try
            out = sim(model, 'StopTime', num2str(StopTime));

            t = out.Vabc.Time;
            V = squeeze(out.Vabc.Data); if size(V,1) ~= numel(t), V = V.'; end
            I = squeeze(out.Iabc.Data); if size(I,1) ~= numel(t), I = I.'; end
            Ts = t(2) - t(1);

            i0  = find(t >= t_ref - Tcyc, 1);          % 1 cycle before the fault
            nS  = round(3*Tcyc/Ts);                    % 3 cycles total
            seg = [V(i0:i0+nS-1,:), I(i0:i0+nS-1,:)];  % nS x 6
            fault_idx = round((t_ref - t(i0))/Ts);     % samples before the fault starts

            X{end+1}      = single(seg);
            y(end+1)      = c;
            meta(end+1,:) = [d, R_f, t_ref, P_load, Q_load, L_total, fault_idx];
        catch err
            nFail = nFail + 1;
            fprintf('Run failed (class %s, n=%d): %s\n', classes{c,1}, n, err.message);
        end

        done = (c-1)*N_PER_CLASS + n;
        if mod(done, 25) == 0 || done == nTotal
            el = toc(tStart);
            fprintf('%4d/%d runs  |  %.0f s elapsed  |  ~%.0f min left\n', ...
                    done, nTotal, el, el/done*(nTotal-done)/60);
        end
    end

    % Save this class to its own file in data/ (each ~7 MB, small enough for
    % GitHub's drag-and-drop upload). Also acts as a checkpoint.
    idx = find(y == c);
    if ~isempty(idx)
        Xc = X(idx);
        S = struct('Xarr', permute(cat(3, Xc{:}), [3 2 1]), ...   % N x 6 x nS (PyTorch Conv1d order)
                   'y', y(idx), 'meta', meta(idx,:), 'metaNames', {metaNames}, ...
                   'classNames', {classNames}, 'Ts', Ts, 'f0', f0);
        save(fullfile(outDir, sprintf('%s_%s.mat', outTag, classes{c,1})), '-struct', 'S', '-v7');
    end
    fprintf('Finished class %-4s (%d/%d)\n', classes{c,1}, c, size(classes,1));
end

fprintf('Done. %d runs saved, %d failed -> %s/%s_*.mat\n', numel(X), nFail, outDir, outTag);

%% ---- Sanity-check plot ---------------------------------------------------
if TEST_MODE && ~isempty(X)
    figure('Name','fault_data_gen test');
    for k = 1:numel(X)
        subplot(3,4,k);
        plot(X{k}(:,4:6)); grid on
        title(sprintf('%s  (R_f = %.2g \\Omega)', classNames{y(k)}, meta(k,2)));
        xline(meta(k,7), '--');
        if k == 1, legend('Ia','Ib','Ic'); end
    end
    sgtitle('Phase currents (A). Dashed line = fault start');
end
