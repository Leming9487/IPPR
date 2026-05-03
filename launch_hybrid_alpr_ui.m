function app = launch_hybrid_alpr_ui()
%LAUNCH_HYBRID_ALPR_UI MATLAB UI for hybrid MATLAB detection + PaddleOCR.
%   User selects a vehicle image. MATLAB performs deterministic plate
%   localization and deskewing; the cropped plate is then sent to PaddleOCR.

app = struct();
app.baseDir = fileparts(mfilename('fullpath'));
app.pythonExe = fullfile(app.baseDir, '.venv-paddleocr310', 'Scripts', 'python.exe');
app.ocrScript = fullfile(app.baseDir, 'paddle_ocr_single_crop.py');

app.fig = uifigure('Name', 'Hybrid ALPR - MATLAB Detection + PaddleOCR', ...
    'Position', [100 100 1180 720]);
app.grid = uigridlayout(app.fig, [4 3]);
app.grid.RowHeight = {42, '1x', '1x', 120};
app.grid.ColumnWidth = {'1x', '1x', '1x'};
app.grid.Padding = [12 12 12 12];
app.grid.RowSpacing = 10;
app.grid.ColumnSpacing = 10;

app.uploadButton = uibutton(app.grid, 'push', 'Text', 'Upload Image', ...
    'FontWeight', 'bold', 'ButtonPushedFcn', @(~, ~) onUpload());
app.uploadButton.Layout.Row = 1;
app.uploadButton.Layout.Column = 1;

app.runButton = uibutton(app.grid, 'push', 'Text', 'Run Detection + OCR', ...
    'Enable', 'off', 'ButtonPushedFcn', @(~, ~) onRun());
app.runButton.Layout.Row = 1;
app.runButton.Layout.Column = 2;

app.statusLabel = uilabel(app.grid, 'Text', 'Select an image to begin.', ...
    'FontWeight', 'bold');
app.statusLabel.Layout.Row = 1;
app.statusLabel.Layout.Column = 3;

app.originalAxes = uiaxes(app.grid);
title(app.originalAxes, 'Original Image');
app.originalAxes.Layout.Row = 2;
app.originalAxes.Layout.Column = 1;

app.localizedAxes = uiaxes(app.grid);
title(app.localizedAxes, 'MATLAB Localized Plate');
app.localizedAxes.Layout.Row = 2;
app.localizedAxes.Layout.Column = 2;

app.deskewedAxes = uiaxes(app.grid);
title(app.deskewedAxes, 'MATLAB Deskewed Crop');
app.deskewedAxes.Layout.Row = 2;
app.deskewedAxes.Layout.Column = 3;

app.preprocessAxes = uiaxes(app.grid);
title(app.preprocessAxes, 'Top-Hat Preprocessing');
app.preprocessAxes.Layout.Row = 3;
app.preprocessAxes.Layout.Column = 1;

app.annotatedAxes = uiaxes(app.grid);
title(app.annotatedAxes, 'PaddleOCR on MATLAB Crop');
app.annotatedAxes.Layout.Row = 3;
app.annotatedAxes.Layout.Column = [2 3];

app.resultPanel = uipanel(app.grid, 'Title', 'Result');
app.resultPanel.Layout.Row = 4;
app.resultPanel.Layout.Column = [1 3];
resultGrid = uigridlayout(app.resultPanel, [2 4]);
resultGrid.RowHeight = {'1x', '1x'};
resultGrid.ColumnWidth = {'1x', '1x', '1x', '2x'};

app.rawLabel = uilabel(resultGrid, 'Text', 'Raw OCR: -', 'FontSize', 18);
app.rawLabel.Layout.Row = 1;
app.rawLabel.Layout.Column = 1;
app.correctedLabel = uilabel(resultGrid, 'Text', 'Corrected: -', ...
    'FontSize', 22, 'FontWeight', 'bold');
app.correctedLabel.Layout.Row = 1;
app.correctedLabel.Layout.Column = 2;
app.confLabel = uilabel(resultGrid, 'Text', 'Confidence: -', 'FontSize', 18);
app.confLabel.Layout.Row = 1;
app.confLabel.Layout.Column = 3;
app.metaLabel = uilabel(resultGrid, 'Text', 'Plate Type / Ratio / Skew: -', ...
    'FontSize', 16);
app.metaLabel.Layout.Row = 1;
app.metaLabel.Layout.Column = 4;
app.detailArea = uitextarea(resultGrid, 'Editable', 'off');
app.detailArea.Layout.Row = 2;
app.detailArea.Layout.Column = [1 4];

app.imagePath = "";
app.lastResult = [];

    function onUpload()
        [file, path] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp', 'Image Files'}, ...
            'Select vehicle image');
        if isequal(file, 0)
            return;
        end
        app.imagePath = string(fullfile(path, file));
        originalImage = imread(app.imagePath);
        imshow(originalImage, 'Parent', app.originalAxes);
        title(app.originalAxes, 'Original Image');
        cla(app.localizedAxes);
        cla(app.deskewedAxes);
        cla(app.preprocessAxes);
        cla(app.annotatedAxes);
        app.rawLabel.Text = 'Raw OCR: -';
        app.correctedLabel.Text = 'Corrected: -';
        app.confLabel.Text = 'Confidence: -';
        app.metaLabel.Text = 'Plate Type / Ratio / Skew: -';
        app.detailArea.Value = {char(app.imagePath)};
        app.statusLabel.Text = 'Image loaded. Ready.';
        app.runButton.Enable = 'on';
    end

    function onRun()
        if strlength(app.imagePath) == 0
            uialert(app.fig, 'Please upload an image first.', 'No Image');
            return;
        end
        app.runButton.Enable = 'off';
        app.uploadButton.Enable = 'off';
        cleanupObj = onCleanup(@() restoreButtons());
        try
            app.statusLabel.Text = 'Running MATLAB detection...';
            drawnow;

            originalImage = imread(app.imagePath);
            [topHatImage, ~, ~] = preprocess_image(originalImage, false);
            [plateCrop, bestCandidate] = localize_plate(topHatImage, originalImage, false);
            [deskewedPlate, ~, skewAngle] = correct_skew(plateCrop, false);

            imshow(topHatImage, 'Parent', app.preprocessAxes);
            title(app.preprocessAxes, 'Top-Hat Preprocessing');
            imshow(plateCrop, 'Parent', app.localizedAxes);
            title(app.localizedAxes, 'MATLAB Localized Plate');
            imshow(deskewedPlate, 'Parent', app.deskewedAxes);
            title(app.deskewedAxes, sprintf('Deskewed %.2f deg', skewAngle));

            runDir = tempname;
            mkdir(runDir);
            tempCleanup = onCleanup(@() cleanupRunDir(runDir));
            cropPath = fullfile(runDir, 'deskewed_plate.png');
            jsonPath = fullfile(runDir, 'ocr_result.json');
            annotatedPath = fullfile(runDir, 'paddle_annotated.png');
            imwrite(deskewedPlate, cropPath);

            app.statusLabel.Text = 'Running PaddleOCR on MATLAB crop...';
            drawnow;
            ocrResult = runPaddle(cropPath, jsonPath, annotatedPath);

            if exist(annotatedPath, 'file')
                annotatedImage = imread(annotatedPath);
                imshow(annotatedImage, 'Parent', app.annotatedAxes);
            else
                imshow(deskewedPlate, 'Parent', app.annotatedAxes);
            end
            title(app.annotatedAxes, 'PaddleOCR on MATLAB Crop');

            app.rawLabel.Text = sprintf('Raw OCR: %s', ocrResult.raw_text);
            app.correctedLabel.Text = sprintf('Corrected: %s', ocrResult.corrected_text);
            app.confLabel.Text = sprintf('Confidence: %.4f', ocrResult.confidence);
            app.metaLabel.Text = sprintf('Type: %s | Ratio: %.2f | Skew: %.2f deg', ...
                bestCandidate.PlateType, bestCandidate.Ratio, skewAngle);

            details = {
                sprintf('Input image: %s', app.imagePath)
                sprintf('Paddle status: %s', ocrResult.status)
                sprintf('Candidate score: %.2f', ocrResult.score)
                'Detections:'
            };
            for k = 1:numel(ocrResult.detections)
                d = ocrResult.detections(k);
                details{end + 1} = sprintf('  %s -> %s | conf %.4f | score %.2f | %s', ...
                    d.raw_text, d.corrected_text, d.confidence, d.score, d.source); %#ok<AGROW>
            end
            if isfield(ocrResult, 'error') && strlength(string(ocrResult.error)) > 0
                details{end + 1} = sprintf('Error: %s', ocrResult.error);
            end
            app.detailArea.Value = details;
            app.statusLabel.Text = 'Done.';
            app.lastResult = ocrResult;
        catch err
            app.statusLabel.Text = 'Failed.';
            uialert(app.fig, err.message, 'ALPR Error');
        end
    end

    function ocrResult = runPaddle(cropPath, jsonPath, annotatedPath)
        if ~exist(app.pythonExe, 'file')
            error('PaddleOCR Python not found: %s', app.pythonExe);
        end
        if ~exist(app.ocrScript, 'file')
            error('OCR bridge script not found: %s', app.ocrScript);
        end
        command = sprintf('"%s" "%s" --image "%s" --json-out "%s" --annotated-out "%s"', ...
            app.pythonExe, app.ocrScript, cropPath, jsonPath, annotatedPath);
        [status, output] = system(command);
        if status ~= 0
            error('PaddleOCR command failed:\n%s', output);
        end
        if ~exist(jsonPath, 'file')
            error('PaddleOCR did not create JSON output.');
        end
        jsonText = fileread(jsonPath);
        ocrResult = jsondecode(jsonText);
    end

    function restoreButtons()
        app.runButton.Enable = 'on';
        app.uploadButton.Enable = 'on';
    end

    function cleanupRunDir(runDir)
        if exist(runDir, 'dir')
            rmdir(runDir, 's');
        end
    end
end
