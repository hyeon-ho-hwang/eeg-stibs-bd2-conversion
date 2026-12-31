function test_stibs_statistics()
% Synthetic fixtures exercise cohort isolation, EEG statistics and reporting.
previous = pwd;
stream = rng(454,'twister');
restoreFolder = onCleanup(@() cd(previous));
restoreRng = onCleanup(@() rng(stream));
scratch = tempname;
mkdir(scratch);
cd(scratch);
fprintf('Synthetic test output: %s\n',scratch);
mkdir(fullfile('data','features'));
mkdir(fullfile('data','clean60s_set'));
n = 60;
ID = "Synthetic"+(1:n)';
Group = repelem((0:2)',20);
BDI_II = randn(n,1);
STAI_S = randn(n,1);
STAI_T = randn(n,1);
T = table(ID,Group,BDI_II,STAI_S,STAI_T);
writetable(T,fullfile('data','features','participants.xlsx'));
for i = n:-1:1
    results(i).SubjectID = char(ID(i)+"_clean60s.set");
    for m = 4:8
        a = struct();
        a.GlobalSTNRI = .25+.20*rand()+.15*Group(i);
        a.braSTNRI_values = rand(1,9);
        M = triu(rand(9),1);
        a.braSTIBS_matrix = M+M.';
        results(i).Analysis.(sprintf('m%d',m)) = a;
    end
end
selected = fullfile('data','clean60s_set');
summary.successful = cellstr(ID + ".set");
summary.failed = {};
for i = 1:n
    % Stand-in bytes for testing file identity without an EEGLAB dependency.
    save(fullfile(selected,ID(i)+"_clean60s.set"),'i','-mat');
    save(fullfile(selected,ID(i)+"_clean60s.fdt"),'i','-mat');
end
summary.selectionIndex = stibs_selection_index(selected,summary);
save(fullfile(selected,'selection_summary_synthetic.mat'),'summary');
selectionIndex = stibs_selection_index(selected);
save(fullfile(selected,'STIBS_STNRI_EffZ_2Donly_seqMC_clean.mat'),'results','selectionIndex');
assemble_stibs_features();
A = readtable(fullfile('data','features','stibs_ml_m4.xlsx'));
assert(height(A)==40 && width(A)==48 && all(A.Group~=2));
assert(~any(ismember({'BDI_II','STAI_S','STAI_T'},A.Properties.VariableNames)));
[o,h,c] = welch_anova_three_groups(4,true);
assert(height(o)==46 && height(h)>=3 && height(c)>=6);
assert(all(isfinite(h.p_GamesHowell)) && all(h.p_GamesHowell>=h.p_param-1e-12));
assert(all(o.q_BH>=o.p_param-1e-12) && all(ismember(h.Variable,o.Variable(o.q_BH<.05))));
assert(all(o.p_perm_adj>=1/5001 & o.p_perm_adj<=1) && all(c.ValidResamples==5000));
[oe,he,ce] = welch_anova_three_groups(5);
assert(height(oe)==46 && height(he)==138 && isempty(ce));
stibs_multivariate_outlier_qc();
assert(isfile(fullfile('data','features','stibs_features_QC_Report.xlsx')));
assert(~isfile(fullfile('data','features','stibs_features_cleaned.xlsx')));
assertFailure(@() extract_clean60s_segment_qc(false),'STIBS:ExistingSelection');
first = fullfile(selected,ID(1)+"_clean60s.fdt");
fid = fopen(first,'ab');
assert(fid~=-1);
fwrite(fid,uint8(1));
fclose(fid);
assertFailure(@() stibs_selection_index(selected),'STIBS:SelectionChanged');
assertFailure(@() assemble_stibs_features(),'STIBS:SelectionChanged');
disp('Synthetic STIBS statistics tests passed.');
end

function assertFailure(task,expected)
try
    task();
catch exception
    assert(strcmp(exception.identifier,expected),'Unexpected error: %s',exception.message);
    return
end
error('The expected error %s did not occur.',expected);
end
