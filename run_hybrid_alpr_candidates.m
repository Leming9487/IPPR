function result = run_hybrid_alpr_candidates(imagePath, showDebug)
%RUN_HYBRID_ALPR_CANDIDATES Detect multiple plate-like regions, then OCR-rank.

if nargin < 2
    showDebug = false;
end

baseDir = fileparts(mfilename('fullpath'));
pythonExe = fullfile(baseDir, '.venv-paddleocr310', 'Scripts', 'python.exe');
ocrScript = fullfile(baseDir, 'paddle_ocr_single_crop.py');
if ~exist(pythonExe, 'file')
    error('run_hybrid_alpr_candidates:MissingPython', ...
        'PaddleOCR Python not found: %s', pythonExe);
end
if ~exist(ocrScript, 'file')
    error('run_hybrid_alpr_candidates:MissingScript', ...
        'OCR bridge script not found: %s', ocrScript);
end

originalImage = imread(imagePath);
[topHatImage, ~, ~] = preprocess_image(originalImage, false);
[fallbackCrop, fallbackCandidate, candidateTable] = ...
    localize_plate(topHatImage, originalImage, false);

candidateTable = add_selection_score(candidateTable);
candidateTable = sortrows(candidateTable, 'SelectionScore', 'descend');
maxCandidates = min(5, height(candidateTable));

runDir = tempname;
mkdir(runDir);
cleanupObj = onCleanup(@() cleanup_dir(runDir)); %#ok<NASGU>

evaluations = struct('Index', {}, 'PlateType', {}, 'Ratio', {}, ...
    'SelectionScore', {}, 'RawText', {}, 'CorrectedText', {}, ...
    'Confidence', {}, 'OcrScore', {}, 'ValidPlate', {}, 'FinalScore', {}, ...
    'CropPath', {}, 'Error', {});

for i = 1:maxCandidates
    row = candidateTable(i, :);
    bbox = get_bbox(row);
    plateCrop = crop_with_padding(originalImage, bbox, 8);
    [deskewedPlate, ~, skewAngle] = correct_skew(plateCrop, false); %#ok<ASGLU>
    cropPath = fullfile(runDir, sprintf('%02d_candidate.png', i));
    jsonPath = fullfile(runDir, sprintf('%02d_candidate.json', i));
    annotatedPath = fullfile(runDir, sprintf('%02d_candidate_annotated.png', i));
    imwrite(deskewedPlate, cropPath);

    ev = struct();
    ev.Index = i;
    ev.PlateType = string(get_plate_type(row));
    ev.Ratio = row.Ratio;
    ev.SelectionScore = row.SelectionScore;
    ev.RawText = "";
    ev.CorrectedText = "";
    ev.Confidence = 0;
    ev.OcrScore = 0;
    ev.ValidPlate = false;
    ev.FinalScore = row.SelectionScore;
    ev.CropPath = string(cropPath);
    ev.Error = "";

    try
        ocrResult = run_paddle(pythonExe, ocrScript, cropPath, jsonPath, annotatedPath);
        ev.RawText = string(ocrResult.raw_text);
        ev.CorrectedText = string(ocrResult.corrected_text);
        ev.Confidence = ocrResult.confidence;
        ev.OcrScore = ocrResult.score;
        ev.ValidPlate = is_valid_plate(ev.CorrectedText);
        ev.FinalScore = score_ocr_candidate(ev);
        if isfield(ocrResult, 'error')
            ev.Error = string(ocrResult.error);
        end
    catch err
        ev.Error = string(err.message);
    end

    evaluations(end + 1) = ev; %#ok<AGROW>
end

validMask = [evaluations.ValidPlate];
if any(validMask)
    validEvaluations = evaluations(validMask);
    [~, bestLocal] = max([validEvaluations.FinalScore]);
    bestEvaluation = validEvaluations(bestLocal);
else
    [~, bestLocal] = max([evaluations.FinalScore]);
    bestEvaluation = evaluations(bestLocal);
end

selectedCandidate = table_to_candidate(candidateTable(bestEvaluation.Index, :));
selectedCrop = crop_with_padding(originalImage, selectedCandidate.BoundingBox, 8);
[selectedDeskewedPlate, selectedBinary, selectedSkewAngle] = ...
    correct_skew(selectedCrop, false);

result = struct();
result.rawString = char(bestEvaluation.RawText);
result.correctedString = char(bestEvaluation.CorrectedText);
result.confidence = bestEvaluation.Confidence;
result.validPlate = bestEvaluation.ValidPlate;
result.bestCandidate = selectedCandidate;
result.plateCrop = selectedCrop;
result.deskewedPlate = selectedDeskewedPlate;
result.deskewedBinary = selectedBinary;
result.skewAngle = selectedSkewAngle;
result.evaluations = struct2table(evaluations);
result.fallbackCrop = fallbackCrop;
result.fallbackCandidate = fallbackCandidate;

if showDebug
    disp(result.evaluations);
end
end

function candidateTable = add_selection_score(candidateTable)
scores = candidateTable.Score;
for k = 1:height(candidateTable)
    ratio = candidateTable.Ratio(k);
    bbox = candidateTable.BoundingBox(k, :);
    width = bbox(3);
    heightBox = bbox(4);
    if strcmp(candidateTable.PlateType{k}, 'SRP')
        if ratio >= 3.0 && ratio <= 7.0 && width >= 55 && heightBox >= 16
            scores(k) = scores(k) * 1.6;
        else
            scores(k) = scores(k) * 1.1;
        end
    else
        if ratio >= 0.85 && ratio <= 1.9 && width >= 35 && heightBox >= 25
            scores(k) = scores(k) * 1.1;
        else
            scores(k) = scores(k) * 0.8;
        end
    end
end
candidateTable.SelectionScore = scores;
end

function finalScore = score_ocr_candidate(ev)
text = char(ev.CorrectedText);
finalScore = ev.SelectionScore + ev.Confidence * 25 + ev.OcrScore * 0.15;
if ev.ValidPlate
    finalScore = finalScore + 100;
end
if ~isempty(regexp(text, '^[A-Z]{1,3}[0-9]{1,4}$', 'once'))
    finalScore = finalScore + 20;
end
if strlength(ev.CorrectedText) >= 4 && strlength(ev.CorrectedText) <= 7
    finalScore = finalScore + 8;
end
end

function tf = is_valid_plate(text)
tf = ~isempty(regexp(char(text), '^[A-Z]{1,3}[0-9]{1,4}$', 'once'));
end

function ocrResult = run_paddle(pythonExe, ocrScript, cropPath, jsonPath, annotatedPath)
command = sprintf('"%s" "%s" --image "%s" --json-out "%s" --annotated-out "%s"', ...
    pythonExe, ocrScript, cropPath, jsonPath, annotatedPath);
[status, output] = system(command);
if status ~= 0
    error('run_hybrid_alpr_candidates:PaddleFailed', ...
        'PaddleOCR command failed:\n%s', output);
end
ocrResult = jsondecode(fileread(jsonPath));
end

function candidate = table_to_candidate(row)
candidate = struct();
candidate.BoundingBox = get_bbox(row);
candidate.Area = row.Area;
candidate.Ratio = row.Ratio;
candidate.PlateType = get_plate_type(row);
candidate.Score = row.Score;
candidate.SelectionScore = row.SelectionScore;
end

function bbox = get_bbox(row)
bbox = row.BoundingBox;
if iscell(bbox)
    bbox = bbox{1};
end
end

function plateType = get_plate_type(row)
plateType = row.PlateType;
if iscell(plateType)
    plateType = plateType{1};
end
end

function cropImage = crop_with_padding(imageIn, bbox, padding)
imageSize = size(imageIn);
x1 = max(1, floor(bbox(1)) - padding);
y1 = max(1, floor(bbox(2)) - padding);
x2 = min(imageSize(2), ceil(bbox(1) + bbox(3)) + padding);
y2 = min(imageSize(1), ceil(bbox(2) + bbox(4)) + padding);
cropImage = imageIn(y1:y2, x1:x2, :);
end

function cleanup_dir(path)
if exist(path, 'dir')
    rmdir(path, 's');
end
end
