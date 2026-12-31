% preprocess_resting_eeg_rest.m
% Resting-state 62-channel EEG preprocessing (1000 Hz) using wavelet artifact
% subtraction, sequential SOBI ocular and ICLabel muscle attenuation, spherical
% interpolation, and REST re-referencing.
% Dependencies: EEGLAB (loadcurry, firfilt, clean_rawdata, AAR/SOBI, ICLabel),
% Wavelet Toolbox, and REST (ref_infinity wrapper).

function preprocess_resting_eeg_rest()
old = rng(20250915,'twister');
restore = onCleanup(@() rng(old));

inputDir    = fullfile('data', 'raw_cdt');
outputDir = fullfile('data', 'preprocessed');
Chanlocs_file  = fullfile('resources', ...
                           'channel_locations_62ch.ced');

if ~exist(inputDir, 'dir')
    error('Input folder does not exist: %s', inputDir);
end
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
if ~isempty(dir(fullfile(outputDir,'*.set'))) || ~isempty(dir(fullfile(outputDir,'*.fdt')))
    error('STIBS:ExistingPreprocessing','Archive previous EEG files before starting a new batch.');
end
if ~exist(Chanlocs_file, 'file')
    error('Channel locations file does not exist: %s', Chanlocs_file);
end

FileData_all = dir(fullfile(inputDir, '*.cdt'));
nFile = numel(FileData_all);
if nFile == 0
    error('No .cdt files found in %s', inputDir);
end
FileList = {FileData_all.name};

chanCrit = 0.485;
chanRemovalThreshold = 0.05;

interpolation_info_file = fullfile(outputDir, 'interpolation_info.mat');
assert(~isfile(interpolation_info_file),'Archive the prior interpolation report before rerunning.');
rejectedParticipants = cell(nFile, 4);
interpolateChan      = cell(nFile, 2);
processed_count = 0;

for iSubj = 1:nFile
    try
        fprintf('Processing recording %d of %d.\n',iSubj,nFile);
        FileName = FileList{iSubj};

        [~, base] = fileparts(FileName);
        assert(~isfile(fullfile(outputDir,[base '.set'])) && ~isfile(fullfile(outputDir,[base '.fdt'])), ...
            'Archive previous output before preprocessing.');
        EEG = loadcurry(fullfile(inputDir, FileName), ...
              'KeepTriggerChannel', 'True', 'CurryLocations', 'False');

        assert(EEG.srate == 1000 && EEG.trials == 1 && ismatrix(EEG.data), ...
            'Expected a continuous 1000 Hz recording.');

        ChanLabel = string({EEG.chanlocs.labels})';
        if isfield(EEG.chanlocs, 'type')
            ChanType = strings(numel(EEG.chanlocs),1);
            for ii = 1:numel(EEG.chanlocs)
                if ~isempty(EEG.chanlocs(ii).type)
                    ChanType(ii) = string(EEG.chanlocs(ii).type);
                else
                    ChanType(ii) = "";
                end
            end
        else
            ChanType = strings(numel(EEG.chanlocs),1);
        end

        Ulab = upper(strtrim(ChanLabel));
        Utyp = upper(strtrim(ChanType));
        UlabNorm = regexprep(Ulab, '[^A-Z0-9]', '');

        isNonEEG = ismember(Utyp,["EOG","VEOG","HEOG","EMG","ECG","EKG","EK","TR","TRG","TRIGGER"]) ...
            | ismember(Ulab,["M1","M2"]) | startsWith(UlabNorm,["HEO","VEO","EK","TR"]) ...
            | contains(UlabNorm,["EOG","EYE","EMG","ZYG","MASSETER","SCM","TEMPORALIS", ...
                                 "ECG","EKG","TRG","TRIGGER"]);

        if any(isNonEEG), EEG = pop_select(EEG, 'nochannel', find(isNonEEG)); end
        assert(EEG.nbchan == 62 && all(isfinite(EEG.data),'all'),'Expected 62 finite EEG channels.');
        EEG = pop_chanedit(EEG, 'load', {Chanlocs_file, 'filetype', 'autodetect'});
        Chanlocsforinterp = EEG.chanlocs;
        assert(isequal(upper(strtrim(string({Chanlocsforinterp.labels}))).',Ulab(~isNonEEG)), ...
            'Location file channel order does not match the recording.');

        EEG = pop_resample(EEG, 250);
        EEG = pop_eegfiltnew(EEG, 1, 45);

        if ~isfield(EEG, 'etc'); EEG.etc = struct(); end
        EEG.etc.filter = struct('type','FIR (Hamming-window)', ...
                                'function','pop_eegfiltnew', ...
                                'locutoff_Hz',1, 'hicutoff_Hz',45, ...
                                'fs_Hz',EEG.srate);

        EEG = pop_clean_rawdata(EEG, 'FlatlineCriterion', 3, ...
            'ChannelCriterion', .1, 'LineNoiseCriterion', 20, ...
            'Highpass', 'off', 'BurstCriterion', 'off', ...
            'WindowCriterion', 'off', 'BurstRejection', 'off', ...
            'Distance', 'Euclidian');

        EEG = pop_clean_rawdata(EEG, 'FlatlineCriterion', 'off', ...
            'ChannelCriterion', chanCrit, 'LineNoiseCriterion', 'off', ...
            'Highpass', 'off', 'BurstCriterion', 'off', 'WindowCriterion', 'off', ...
            'BurstRejection','off', 'Distance','Euclidian');

        remaining_channels = {EEG.chanlocs.labels};
        original_channels  = {Chanlocsforinterp.labels};
        removed_channels   = setdiff(original_channels, remaining_channels);

        if numel(removed_channels) > numel(Chanlocsforinterp) * chanRemovalThreshold
            fprintf('Skipping subject %d: removed >5%% channels\n', iSubj);

            rejectedParticipants{iSubj,1} = FileName;
            rejectedParticipants{iSubj,2} = num2str(numel(removed_channels));
            rejectedParticipants{iSubj,3} = 'Too many channels removed';
            continue;
        end

        if ~isempty(removed_channels)
            EEG = pop_interp(EEG, Chanlocsforinterp, 'spherical');
        end
        EEG.data = double(EEG.data);
        artifacts = wdenoise(EEG.data.',8,'Wavelet','bior4.4','DenoisingMethod','Bayes', ...
            'ThresholdRule','Soft','NoiseEstimate','LevelDependent');
        EEG.data = EEG.data - artifacts.';

        EEG = removeOcularComponents(EEG);
        dataRank = rank(double(EEG.data));
        assert(dataRank > 1,'Insufficient rank for ICA.');
        if dataRank < EEG.nbchan
            EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, ...
                             'pca', dataRank, 'rndreset', 'off', 'interrupt', 'off');
        else
            EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, ...
                             'rndreset', 'off', 'interrupt', 'off');
        end

        EEG = pop_iclabel(EEG, 'default');

        P      = EEG.etc.ic_classification.ICLabel.classifications;
        assert(size(P,2)==7 && all(isfinite(P),'all'),'Invalid ICLabel probabilities.');
        p_mus  = P(:,2);
        p_brn  = P(:,1);

        if ~isfield(EEG, 'icaact') || isempty(EEG.icaact)
            EEG.icaact = (EEG.icaweights * EEG.icasphere) * double(EEG.data);
        end
        varIC = var(double(EEG.icaact), 0, 2);

        idx_cand = find(p_mus >= 0.5);

        score = p_mus .* sqrt(varIC) .* (1 - p_brn);

        if ~isempty(idx_cand)
            C = [idx_cand, score(idx_cand), p_brn(idx_cand)];
            C = sortrows(C, [-2 3]);
            idx_sorted = C(:,1);
        else
            idx_sorted = [];
        end

        maxRemove = floor(size(EEG.icaweights, 1) * 0.20);
        if ~isempty(idx_sorted) && maxRemove > 0
            rm_list = idx_sorted(1:min(maxRemove, numel(idx_sorted)));
            EEG = pop_subcomp(EEG, rm_list, 0);
        else
            fprintf('No EMG ICs >= 0.5 for subject %d\n', iSubj);
        end

        EEG = ref_infinity(EEG);
        assert(all(isfinite(EEG.data),'all') && EEG.nbchan==62 && EEG.srate==250, ...
            'Invalid output after REST re-referencing.');
        outname = [base, '.set'];
        pop_saveset(EEG, 'filename', outname, 'filepath', outputDir);
        if ~isempty(removed_channels)
            interpolateChan{iSubj,1} = FileName;
            interpolateChan{iSubj,2} = strjoin(removed_channels, ', ');
        end
        processed_count = processed_count + 1;

        clear EEG;

    catch ME
        warning('EEG:Preprocess','Recording %d failed (%s): %s',iSubj,ME.identifier,ME.message);

        rejectedParticipants{iSubj, 1} = FileName;
        rejectedParticipants{iSubj, 4} = 'Error during processing';
        clear EEG;
    end
end

save(interpolation_info_file, 'rejectedParticipants', 'interpolateChan');

fprintf('Processed %d of %d recordings.\n', processed_count, nFile);

rejected_count = sum(~cellfun(@isempty, rejectedParticipants(:,1)));
fprintf('Total rejected: %d (%.2f%%)\n', rejected_count, round(100*rejected_count/nFile,2));

interpolated_count = sum(~cellfun(@isempty, interpolateChan(:,1)));
fprintf('Participants with interpolated channels: %d (%.2f%%)\n', interpolated_count, round(100*interpolated_count/nFile,2));

assert(processed_count>0,'No recording was processed successfully.');
end

function EEG = removeOcularComponents(EEG)
    % Prefer component-level AAR functions so the S1.3 cap can be verified.
    if exist('sobi_ifc','file') && exist('eog_fd','file')
        X = double(EEG.data);
        centered = X-mean(X,2);
        opts = struct('eigratio',1e6,'nbcorr',min(100,floor(size(X,2)/3)));
        W = real(sobi_ifc(centered,opts));
        assert(~isempty(W) && all(isfinite(W),'all'),'Invalid SOBI separation matrix.');
        Y = W*centered;
        [flagged,order] = eog_fd(Y,struct('range',[2 4],'method','sevcik_mean'));
        ordered = intersect(order(:),flagged(:),'stable');
        assert(numel(ordered)==numel(flagged),'Inconsistent AAR component ranking.');
        limit = floor(.2*size(W,1));
        selected = ordered(1:min(limit,numel(ordered)));
        mixing = pinv(W);
        EEG.data = X-mixing(:,selected)*Y(selected,:);
        EEG.etc.sobiQC = struct('verified',true,'total',size(W,1), ...
            'flagged',numel(flagged),'removed',numel(selected),'limit',limit);
    else
        warning('EEG:SobicountUnavailable', ...
            ['The AAR wrapper does not expose SOBI component counts. ', ...
             'Verify the 20%% ocular removal cap before interpreting this recording.']);
        duration = size(EEG.data,2)/EEG.srate;
        EEG = pop_autobsseog(EEG,duration,duration,'sobi',{'eigratio',1e6}, ...
            'eog_fd',{'range',[2 4]});
        EEG.etc.sobiQC = struct('verified',false,'total',NaN,'flagged',NaN,'removed',NaN,'limit',NaN);
    end
end
