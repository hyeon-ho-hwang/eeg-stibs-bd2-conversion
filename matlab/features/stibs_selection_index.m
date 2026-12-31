function index = stibs_selection_index(folder,summary)
% Bind each successful QC decision to both files of the selected EEG dataset.
verify = nargin == 1;
if verify
    reports = dir(fullfile(folder,'selection_summary_*.mat'));
    assert(isscalar(reports),'STIBS:SelectionReport','A single completed selection report is required.');
    report = load(fullfile(folder,reports.name),'summary');
    summary = report.summary;
end
assert(isempty(summary.failed) && ~isempty(summary.successful), ...
    'STIBS:IncompleteSelection','No complete batch of accepted recordings is available.');
names = sort(regexprep(string(summary.successful(:)),'[.][sS][eE][tT]$','_clean60s.set'));
files = dir(fullfile(folder,'*_clean60s.set'));
assert(numel(unique(lower(names)))==numel(names) && isequal(names,sort(string({files.name}).')), ...
    'STIBS:SelectionMismatch','The selected files do not match the successful recordings in the QC report.');
hashes = strings(numel(names),2);
for i = 1:numel(names)
    [~,stem] = fileparts(names(i));
    hashes(i,1) = digest_file(fullfile(folder,names(i)));
    hashes(i,2) = digest_file(fullfile(folder,stem+".fdt"));
end
index = table(names,hashes(:,1),hashes(:,2),'VariableNames',{'FileName','SetSHA256','FdtSHA256'});
if verify
    assert(isfield(summary,'selectionIndex') && isequal(index,summary.selectionIndex), ...
        'STIBS:SelectionChanged','The selection is unverified or has changed. Repeat selection in a fresh directory.');
end
end

function digest = digest_file(filename)
assert(usejava('jvm'),'STIBS:NoJVM','SHA-256 verification requires the MATLAB JVM.');
fid = fopen(filename,'rb');
assert(fid~=-1,'STIBS:MissingSelection','Cannot read a required SET or FDT file.');
closeFile = onCleanup(@() fclose(fid));
md = java.security.MessageDigest.getInstance('SHA-256');
assert(fseek(fid,0,'eof')==0,'STIBS:SelectionRead','Cannot determine the selected file size.');
remaining = ftell(fid);
assert(remaining>0 && fseek(fid,0,'bof')==0,'STIBS:SelectionRead','Empty or unreadable selection file.');
while remaining>0
    count = min(remaining,1048576);
    bytes = fread(fid,count,'*int8');
    assert(numel(bytes)==count,'STIBS:SelectionRead','Incomplete selection file read.');
    md.update(bytes);
    remaining = remaining-count;
end
assert(isempty(fread(fid,1,'*int8')),'STIBS:SelectionRead','Selected file grew during verification.');
digest = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
