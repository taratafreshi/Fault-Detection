%% arc_data_gen.m
% Makes ARCING high-impedance faults (HIFs) to TEST the trained models.
% These runs are never used for training or for tuning anything.
%
% Arc model ("two-diode model"): from the faulted phase to ground there are
% two paths, switched in at t_fault by a breaker:
%
%   phase --Brk--+-- Rp --|>|-- ground     conducts only when v >  Vp
%                |       (Vf = Vp)
%                +-- Rn --|<|-- ground     conducts only when v < -Vn
%                        (Vf = Vn)
%
% The diode forward voltage Vf plays the role of the arc voltage: no current
% flows until the phase voltage is above Vp (or below -Vn). That gives the
% flat "dead zones" near every zero crossing, and Vp ~= Vn, Rp ~= Rn makes the
% positive and negative half-cycles different (asymmetry), like a real arc in soil.
%
% The feeder is the SAME 20 km feeder as the training data, so the only new
% thing the models see is the arcing fault itself.
%
% How to run (in the folder that has fault_model.slx from build_feeder.m):
%   1. TEST_MODE = true   -> builds arc_model.slx, 1 run per phase, plots them
%                            and prints checks (~1-2 min)
%   2. TEST_MODE = false  -> 100 runs per phase -> data/arc_AG.mat, arc_BG.mat, arc_CG.mat
% fault_model.slx itself is not changed.

clear; clc;

%% ---- Settings ----------------------------------------------------------
TEST_MODE   = true;
N_PER_PHASE = 100;
seed        = 3;                % train used 1, newfeeder used 2

src   = 'fault_model';
model = 'arc_model';

L_total = 20;  P_nom = 5e6;  Q_nom = 1.5e6;   % same feeder as the training data
f0       = 60;   Tcyc = 1/f0;
t_nom    = 0.1;                 % earliest fault time (s)
StopTime = 0.2;                 % s
Vpk      = 27.6e3*sqrt(2)/sqrt(3);   % 22.5 kV peak phase-to-ground voltage

outTag = 'arc';
if TEST_MODE
    N_PER_PHASE = 1;
    outTag = 'arctest';
end
outDir = fullfile(pwd, 'data');
if ~isfolder(outDir), mkdir(outDir); end

%% ---- Build arc_model.slx: copy of fault_model + three arc branches ------
if ~isfile([src '.slx'])
    error('fault_model.slx is not in %s. Run build_feeder here first.', pwd);
end
if bdIsLoaded(model), close_system(model, 0); end
if isfile([model '.slx']), delete([model '.slx']); end
load_system(src);
save_system(src, model);        % saves a copy named arc_model.slx; the open model is now arc_model

% default values so the model compiles (the loop below changes them)
L1 = 10; L2 = 10; P_load = P_nom; Q_load = Q_nom;
R_f = 1;
t_fault = StopTime + 1;         % old resistive Fault block ([t_fault 10]) closes at 1.2 s: after the sim ends, so never
Vp = 8e3; Vn = 7e3; Rp = 300; Rn = 350;
tA = 10; tB = 10; tC = 10;      % closing time of each phase's arc breaker (10 s = never)

fprintf('Adding the arc branches (block lookup can take ~30 s)...\n');
lineHandles = get_param([model '/Line1'], 'PortHandles');   % RConn(1..3) = phases a, b, c at the fault point
P = 'ABC';
for k = 1:3
    x0 = 250 + 260*(k-1);  y0 = 450;
    brk = addb(model, 'Breaker',           ['Brk' P(k)], [x0      y0    x0+40  y0+30]);
    rp  = addb(model, 'Series RLC Branch', ['Rp'  P(k)], [x0+80   y0-50 x0+120 y0-20]);
    rn  = addb(model, 'Series RLC Branch', ['Rn'  P(k)], [x0+80   y0+50 x0+120 y0+80]);
    dp  = addb(model, 'Diode',             ['Dp'  P(k)], [x0+150  y0-50 x0+180 y0-20]);
    dn  = addb(model, 'Diode',             ['Dn'  P(k)], [x0+150  y0+50 x0+180 y0+80]);
    gnd = addb(model, 'Ground',            ['Gnd' P(k)], [x0+210  y0+100 x0+230 y0+120]);

    % breaker: starts open, closes at tA / tB / tC (internal timer, no control input)
    setany(brk, {'External','ExternalControl'}, 'off', true);
    setany(brk, {'InitialState'}, '0', true);              % 0 = open (also the default)
    pbk = get_param(brk, 'PortHandles');
    if isempty(pbk.Inport)
        setany(brk, {'SwitchingTimes','SwitchTimes'}, ['t' P(k)]);
    else
        % this MATLAB version still gives the breaker a control input 'c':
        % drive it with a step from 0 (open) to 1 (closed) at tA / tB / tC
        stp = add_block('simulink/Sources/Step', [model '/Step' P(k)], 'Position', [x0-70 y0-45 x0-40 y0-15], ...
                        'Time', ['t' P(k)], 'Before', '0', 'After', '1');
        ps = get_param(stp, 'PortHandles');
        add_line(model, ps.Outport(1), pbk.Inport(1), 'autorouting', 'on');
        fprintf('  Brk%s has a control input: driving it with a step at t%s\n', P(k), P(k));
    end
    % resistors
    setany(rp, {'BranchType'}, 'R');  setany(rp, {'Resistance'}, 'Rp');
    setany(rn, {'BranchType'}, 'R');  setany(rn, {'Resistance'}, 'Rn');
    % diodes: forward voltage = arc voltage; 1 Mohm snubber so almost no current leaks when off
    for dd = [dp dn]
        setany(dd, {'Ron'}, '1e-3');
        setany(dd, {'Lon'}, '0');
        setany(dd, {'Rs','SnubberResistance'}, '1e6');
        setany(dd, {'Cs','SnubberCapacitance'}, 'inf');
        setany(dd, {'Measurements'}, 'off', true);         % no Simulink output port needed
    end
    setany(dp, {'Vf','ForwardVoltage'}, 'Vp');
    setany(dn, {'Vf','ForwardVoltage'}, 'Vn');

    % wiring (Diode: left port = anode, right port = cathode)
    pb = get_param(brk,'PortHandles'); prp = get_param(rp,'PortHandles'); prn = get_param(rn,'PortHandles');
    pdp = get_param(dp,'PortHandles'); pdn = get_param(dn,'PortHandles');
    pg  = get_param(gnd,'PortHandles'); g = [pg.LConn pg.RConn];
    add_line(model, lineHandles.RConn(k), pb.LConn(1), 'autorouting','on');  % phase k -> breaker
    add_line(model, pb.RConn(1),  prp.LConn(1), 'autorouting','on');         % breaker -> Rp
    add_line(model, pb.RConn(1),  prn.LConn(1), 'autorouting','on');         % breaker -> Rn
    add_line(model, prp.RConn(1), pdp.LConn(1), 'autorouting','on');         % Rp -> anode of Dp
    add_line(model, pdp.RConn(1), g(1),         'autorouting','on');         % cathode of Dp -> ground
    add_line(model, prn.RConn(1), pdn.RConn(1), 'autorouting','on');         % Rn -> cathode of Dn (flipped)
    add_line(model, pdn.LConn(1), g(1),         'autorouting','on');         % anode of Dn -> ground
end
save_system(model);
fprintf('Saved %s.slx\n', model);
if TEST_MODE, open_system(model); end

%% ---- Main loop -----------------------------------------------------------
classNames = {'AG','BG','CG','AB','BC','CA','ABG','BCG','CAG','ABC','NONE'};   % same as fault_data_gen.m
metaNames  = {'d_km','Vp_V','Vn_V','Rp_ohm','Rn_ohm','t_fault_s','P_load_W','Q_load_var','L_total_km','fault_idx'};
rng(seed);
nTotal = 3*N_PER_PHASE;  tStart = tic;  nFail = 0;
if TEST_MODE, figure('Name','arc_data_gen test'); end

for k = 1:3                      % AG, BG, CG (HIFs are single phase to ground, e.g. a fallen conductor)
    X = {}; meta = [];
    for n = 1:N_PER_PHASE
        d      = 1 + rand*(L_total - 2);
        L1     = d;  L2 = L_total - d;
        scale  = 0.7 + 0.6*rand;
        P_load = P_nom*scale;  Q_load = Q_nom*scale;
        Vp     = Vpk*(0.10 + 0.40*rand);                 % arc voltage: 10-50% of the peak
        Vn     = Vp*(0.8 + 0.4*rand);                    % negative half slightly different
        Rp     = 10^(log10(100) + rand*(log10(1000) - log10(100)));   % 100-1000 ohm, log-uniform
        Rn     = Rp*(0.8 + 0.4*rand);
        t_ref  = t_nom + rand*Tcyc;                      % random point on the wave
        if TEST_MODE
            d = 10; L1 = 10; L2 = 10;
            Vp = 0.35*Vpk; Vn = 0.30*Vpk; Rp = 300; Rn = 400;
        end
        tA = 10; tB = 10; tC = 10;
        switch k
            case 1, tA = t_ref;
            case 2, tB = t_ref;
            case 3, tC = t_ref;
        end

        try
            out = sim(model, 'StopTime', num2str(StopTime));
            t = out.Vabc.Time;
            V = squeeze(out.Vabc.Data); if size(V,1) ~= numel(t), V = V.'; end
            I = squeeze(out.Iabc.Data); if size(I,1) ~= numel(t), I = I.'; end
            Ts = t(2) - t(1);
            i0  = find(t >= t_ref - Tcyc, 1);
            nS  = round(3*Tcyc/Ts);
            seg = [V(i0:i0+nS-1,:), I(i0:i0+nS-1,:)];
            fault_idx = round((t_ref - t(i0))/Ts);
            X{end+1} = single(seg);
            meta(end+1,:) = [d, Vp, Vn, Rp, Rn, t_ref, P_load, Q_load, L_total, fault_idx];

            if TEST_MODE
                iRes = sum(seg(:,4:6), 2);                       % 3I0 at the relay ~ arc current
                pre  = iRes(1:fault_idx);  post = iRes(end-round(Tcyc/Ts)+1:end);   % last cycle
                fprintf('\n%s arc test run:\n', classNames{k});
                fprintf('  3I0 before the fault: %.1f A peak (expect ~0)\n', max(abs(pre)));
                fprintf('  3I0 after:  +%.0f A / -%.0f A peak (expect about +%.0f / -%.0f)\n', ...
                        max(post), -min(post), (Vpk-Vp)/Rp, (Vpk-Vn)/Rn);
                fprintf('  near-zero part of the cycle: %.0f%% (look for flat steps near each zero crossing in the plot;\n', ...
                        100*mean(abs(post) < 0.03*max(abs(post))));
                fprintf('   the relay-side 3I0 is not exactly 0 there because some current circulates through the grounded load)\n');
                subplot(3,1,k);
                tt = 1e3*(0:nS-1)*Ts;
                yyaxis left;  plot(tt, seg(:,k)/1e3);  ylabel(sprintf('V_%s (kV)', lower(P(k))));
                yyaxis right; plot(tt, iRes);          ylabel('3I_0 (A)');
                xline(1e3*fault_idx*Ts, '--'); grid on
                title(sprintf('%s arcing fault: V_p = %.1f kV, V_n = %.1f kV, R_p = %.0f \\Omega, R_n = %.0f \\Omega', ...
                              classNames{k}, Vp/1e3, Vn/1e3, Rp, Rn));
            end
        catch err
            nFail = nFail + 1;
            fprintf('Run failed (%s, n=%d): %s\n', classNames{k}, n, err.message);
        end

        done = (k-1)*N_PER_PHASE + n;
        if mod(done, 25) == 0 || done == nTotal
            el = toc(tStart);
            fprintf('%4d/%d runs  |  %.0f s elapsed  |  ~%.0f min left\n', done, nTotal, el, el/done*(nTotal-done)/60);
        end
    end

    if ~isempty(X)
        S = struct('Xarr', permute(cat(3, X{:}), [3 2 1]), ...      % N x 6 x nS
                   'y', k*ones(1, numel(X)), 'meta', meta, 'metaNames', {metaNames}, ...
                   'classNames', {classNames}, 'Ts', Ts, 'f0', f0);
        save(fullfile(outDir, sprintf('%s_%s.mat', outTag, classNames{k})), '-struct', 'S', '-v7');
    end
end
if TEST_MODE, xlabel('time (ms)'); sgtitle('Arc test runs (dashed = arc breaker closes)'); end
fprintf('Done. %d runs failed. Files: %s/%s_*.mat\n', nFail, outDir, outTag);

% =========================================================================
function h = addb(model, libName, newName, pos)
src = findLib(libName);
h = add_block(src, [model '/' newName], 'Position', pos);
fprintf('  added %-20s from %s\n', libName, src);
end

function src = findLib(name)
% Find a block in the Specialized Power Systems library by name (shallowest match).
persistent cache
if isempty(cache), cache = containers.Map(); end
if isKey(cache, name), src = cache(name); return; end
libs = {'powerlib', 'spsLib', 'sps_lib'};
for i = 1:numel(libs)
    try
        load_system(libs{i});
    catch
        continue
    end
    for depth = [3 12]
        hits = find_system(libs{i}, 'SearchDepth', depth, 'FollowLinks','on', ...
                           'LookUnderMasks','all', 'Name', name);
        if ~isempty(hits)
            [~, j] = min(cellfun(@(p) sum(p=='/'), hits));
            src = hits{j};
            cache(name) = src;
            return
        end
    end
end
error('Could not find the "%s" block in the Specialized Power Systems library.', name);
end

function ok = setany(blk, names, val, quiet)
% Set the first parameter name in "names" that the block has. Warns (unless
% quiet) if none of them exist, and lists the names the block does have.
if nargin < 4, quiet = false; end
ok = false;
dp = get_param(blk, 'DialogParameters');
for i = 1:numel(names)
    if isfield(dp, names{i})
        try
            set_param(blk, names{i}, val);  ok = true;
        catch err
            if ~quiet
                warning('arc:param', 'Could not set %s.%s = %s (%s)', get_param(blk,'Name'), names{i}, val, err.message);
            end
        end
        return
    end
end
if ~quiet
    warning('arc:param', '"%s" has none of {%s}: set it to %s by hand. Its parameters are: %s', ...
            get_param(blk,'Name'), strjoin(names, ', '), val, strjoin(fieldnames(dp)', ', '));
end
end
