function build_feeder()
%BUILD_FEEDER  Builds fault_model.slx, the 27.6 kV radial feeder used to
% generate the fault dataset. Run it once from the project folder:
%
%   >> build_feeder
%
% Needs MATLAB R2024a/b with Simscape Electrical (Specialized Power Systems).
%
% Circuit (all three-phase):
%
%   Source --- V-I meas. --- PI line (L1 km) ---+--- PI line (L2 km) --- Load
%   27.6 kV    (relay)                          |
%                                         Three-Phase Fault (R_f)
%
% The blocks read these variables from the base workspace, and
% fault_data_gen.m changes them on every run:
%   L1, L2   line length before / after the fault (km)
%   R_f      fault resistance (ohm)
%   t_fault  time the fault starts (s)
%   P_load, Q_load   load active / reactive power (W / var)

model = 'fault_model';
Ts    = 50e-6;                         % 20 kHz sampling

% ---- default values so the model can compile on its own -----------------
assignin('base','L1',10);       assignin('base','L2',10);
assignin('base','R_f',0.01);    assignin('base','t_fault',0.1);
assignin('base','P_load',5e6);  assignin('base','Q_load',1.5e6);

% ---- start from an empty model ------------------------------------------
if bdIsLoaded(model), close_system(model, 0); end
if exist([model '.slx'], 'file'), delete([model '.slx']); end
new_system(model);
open_system(model);

% ---- add blocks -----------------------------------------------------------
fprintf('Looking up Specialized Power Systems blocks (can take ~30 s)...\n');
pg   = addb(model, 'powergui',                    'powergui',  [ 20  20 110  60]);
src  = addb(model, 'Three-Phase Source',          'Source',    [ 40 150  90 230]);
vi   = addb(model, 'Three-Phase V-I Measurement', 'VI',        [170 150 220 230]);
ln1  = addb(model, 'Three-Phase PI Section Line', 'Line1',     [300 150 360 230]);
ln2  = addb(model, 'Three-Phase PI Section Line', 'Line2',     [470 150 530 230]);
flt  = addb(model, 'Three-Phase Fault',           'Fault',     [395 280 445 340]);
ld   = addb(model, 'Three-Phase Series RLC Load', 'Load',      [610 160 670 220]);
twV  = add_block('simulink/Sinks/To Workspace', [model '/ToWsV'], 'Position', [300  40 380 70]);
twI  = add_block('simulink/Sinks/To Workspace', [model '/ToWsI'], 'Position', [300  90 380 120]);

% ---- block parameters -----------------------------------------------------
setp(pg,  'SimulationMode','Discrete', 'SampleTime', num2str(Ts));

setp(src, 'Voltage','27.6e3', 'Frequency','60', 'PhaseAngle','0', ...
          'InternalConnection','Yg', 'BaseVoltage','27.6e3');

setp(vi,  'VoltageMeasurement','phase-to-ground', 'CurrentMeasurement','yes', ...
          'SetLabelV','off', 'SetLabelI','off', 'Vpu','off', 'Ipu','off');

% Typical 27.6 kV overhead distribution line (positive / zero sequence, per km)
lineR = '[0.19 0.48]';      % ohm/km
lineL = '[1.03e-3 3.7e-3]'; % H/km
lineC = '[12e-9 5e-9]';     % F/km  (C1 >= 1/(c^2*L1) keeps wave speed < light speed)
setp(ln1, 'Frequency','60', 'Resistances',lineR, 'Inductances',lineL, ...
          'Capacitances',lineC, 'Length','L1');
setp(ln2, 'Frequency','60', 'Resistances',lineR, 'Inductances',lineL, ...
          'Capacitances',lineC, 'Length','L2');

% R_f sits in each faulted phase. Ground path adds 0.01 ohm.
% (AG: R_f total, AB: 2*R_f between phases.)
setp(flt, 'FaultA','on', 'FaultB','off', 'FaultC','off', 'GroundFault','on', ...
          'SwitchTimes','[t_fault 10]', 'FaultResistance','R_f', ...
          'GroundResistance','0.01');

setp(ld,  'Configuration','Y (grounded)', 'NominalVoltage','27.6e3', ...
          'NominalFrequency','60', 'ActivePower','P_load', ...
          'InductivePower','Q_load', 'CapacitivePower','0');

set_param(twV, 'VariableName','Vabc', 'SaveFormat','Timeseries', 'SampleTime','-1');
set_param(twI, 'VariableName','Iabc', 'SaveFormat','Timeseries', 'SampleTime','-1');

% ---- wiring (three phases each) --------------------------------------------
wire3(model, phys(src,'all'), phys(vi,'L'),    'Source -> V-I');
wire3(model, phys(vi,'R'),    phys(ln1,'L'),   'V-I -> Line1');
wire3(model, phys(ln1,'R'),   phys(ln2,'L'),   'Line1 -> Line2');
wire3(model, phys(ln1,'R'),   phys(flt,'all'), 'junction -> Fault');
wire3(model, phys(ln2,'R'),   phys(ld,'all'),  'Line2 -> Load');

ph = get_param(vi, 'PortHandles');
if numel(ph.Outport) < 2
    error(['The V-I Measurement block has %d output ports (need 2: Vabc and Iabc). ' ...
           'Open it and set Voltage measurement = phase-to-ground, Current measurement = yes, ' ...
           'with "Use a label" unticked.'], numel(ph.Outport));
end
add_line(model, 'VI/1', 'ToWsV/1', 'autorouting','on');
add_line(model, 'VI/2', 'ToWsI/1', 'autorouting','on');

% ---- solver settings --------------------------------------------------------
% FixedStepAuto = discrete solver when powergui is discrete, ODE solver otherwise
set_param(model, 'StopTime','0.2', 'SolverType','Fixed-step', ...
          'Solver','FixedStepAuto', 'FixedStep',num2str(Ts), ...
          'ReturnWorkspaceOutputs','on');

save_system(model);
fprintf('Saved %s.slx\n', model);

% ---- quick test: bolted AG fault at 10 km -------------------------------------
fprintf('Test run: AG fault, 10 km, R_f = 0.01 ohm, starts at t = 0.1 s ...\n');
out = sim(model);
t = out.Vabc.Time;
V = squeeze(out.Vabc.Data); if size(V,1) ~= numel(t), V = V.'; end
I = squeeze(out.Iabc.Data); if size(I,1) ~= numel(t), I = I.'; end
pre  = t > 0.05 & t < 0.1;
post = t > 0.12;
fprintf('  Sample time: %.1f us (%d samples)\n', 1e6*(t(2)-t(1)), numel(t));
fprintf('  Peak phase voltage before fault: %.1f kV (expect about 22.5)\n', max(abs(V(pre,1)))/1e3);
fprintf('  Peak Ia before fault: %.0f A (expect about 150)\n', max(abs(I(pre,1))));
fprintf('  Peak Ia after fault:  %.0f A (should be much larger)\n', max(abs(I(post,1))));

figure('Name','build_feeder test run');
subplot(2,1,1); plot(t, V/1e3); ylabel('V (kV)'); legend('Va','Vb','Vc'); grid on
title('Test run: AG fault at t = 0.1 s');
subplot(2,1,2); plot(t, I);     ylabel('I (A)');  legend('Ia','Ib','Ic'); grid on
xlabel('time (s)');
end

% =========================================================================
function h = addb(model, libName, newName, pos)
% Find a block in the Specialized Power Systems library by name and add it.
src = findLib(libName);
h = add_block(src, [model '/' newName], 'Position', pos);
fprintf('  added %-30s from %s\n', libName, src);
end

function src = findLib(name)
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
            [~, k] = min(cellfun(@(p) sum(p=='/'), hits));   % shallowest match
            src = hits{k};
            cache(name) = src;
            return
        end
    end
end
error(['Could not find the "%s" block. Check that Simscape Electrical is installed ' ...
       '(type "powerlib" in the Command Window - it should open the Specialized ' ...
       'Power Systems library).'], name);
end

function setp(blk, varargin)
% set_param that warns (instead of crashing) if a parameter name is different
% in your MATLAB version, and lists the names the block does have.
dp = get_param(blk, 'DialogParameters');
for k = 1:2:numel(varargin)
    name = varargin{k}; val = varargin{k+1};
    if ~isfield(dp, name)
        warning('build_feeder:param', ...
            '"%s" has no parameter "%s" - set "%s" by hand in its dialog.\nIts parameters are: %s', ...
            get_param(blk,'Name'), name, val, strjoin(fieldnames(dp)', ', '));
        continue
    end
    try
        set_param(blk, name, val);
    catch err
        warning('build_feeder:param', 'Could not set %s.%s = %s (%s)', ...
            get_param(blk,'Name'), name, val, err.message);
    end
end
end

function p = phys(blk, side)
% Physical (electrical) port handles of a block: 'L' left, 'R' right, or 'all'.
ph = get_param(blk, 'PortHandles');
switch side
    case 'L',   p = ph.LConn;
    case 'R',   p = ph.RConn;
    otherwise,  p = [ph.LConn ph.RConn];
end
end

function wire3(model, a, b, what)
if numel(a) < 3 || numel(b) < 3
    error('Wiring %s: expected 3 electrical ports on each side, found %d and %d.', ...
          what, numel(a), numel(b));
end
for k = 1:3
    add_line(model, a(k), b(k), 'autorouting','on');
end
end
