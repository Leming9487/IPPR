function [plateCrop, bestCandidate, candidateTable, debugImages] = localize_plate(preprocessedImage, originalImage, showDebug)
%LOCALIZE_PLATE Locate the most plausible Malaysian license plate region.
%   [plateCrop, bestCandidate, candidateTable] = LOCALIZE_PLATE(preprocessedImage)
%   detects vertical Sobel edges, binarizes with Otsu's method, bridges gaps
%   between characters through morphology, then applies MLS geometry rules.
%
%   Blob Ratio Test:
%     Width / Height >= 2.0       -> Single-Row Plate candidate
%     0.6 < Width / Height < 2.0  -> Double-Row Plate candidate
%
%   The function returns the best scoring crop. Pass originalImage when you
%   want the crop from the unprocessed source instead of the top-hat image.

if nargin < 2 || isempty(originalImage)
    originalImage = preprocessedImage;
end

if nargin < 3
    showDebug = true;
end

if ndims(preprocessedImage) == 3
    workImage = rgb2gray(preprocessedImage);
else
    workImage = preprocessedImage;
end
workImage = im2uint8(workImage);

if ndims(originalImage) == 3
    originalGray = rgb2gray(originalImage);
else
    originalGray = originalImage;
end
originalGray = im2uint8(originalGray);

% Vertical stroke boundaries dominate white-on-black license plate text.
sobelVertical = fspecial('sobel')';
verticalEdges = imfilter(im2double(workImage), sobelVertical, 'replicate');
verticalEdges = mat2gray(abs(verticalEdges));

threshold = graythresh(verticalEdges);
edgeMask = imbinarize(verticalEdges, threshold);

% Keep only vertical edges that are also supported by bright top-hat
% responses. This prevents high-contrast car body/background edges from
% becoming the dominant connected component.
brightMask = imbinarize(workImage, graythresh(workImage));
edgeMask = edgeMask & brightMask;

% Clean tiny speckles before bridging glyphs. Dilation joins adjacent
% character edge responses; closing seals small gaps so the full plate text
% cluster becomes one connected component.
edgeMask = bwareaopen(edgeMask, 20);
dilatedMask = imdilate(edgeMask, strel('rectangle', [4 17]));
closedMask = imclose(dilatedMask, strel('rectangle', [7 31]));
closedMask = imfill(closedMask, 'holes');
closedMask = bwareaopen(closedMask, 150);

cc = bwconncomp(closedMask);
stats = regionprops(cc, 'BoundingBox', 'Area', 'Extent', 'Solidity');

rows = [];
candidateStruct = struct('BoundingBox', {}, 'Area', {}, 'Ratio', {}, ...
    'PlateType', {}, 'Score', {});

imageArea = numel(closedMask);
for k = 1:numel(stats)
    bbox = stats(k).BoundingBox;
    width = bbox(3);
    height = bbox(4);
    if width < 25 || height < 12
        continue;
    end
    if width > 0.75 * size(closedMask, 2) || height > 0.35 * size(closedMask, 1)
        continue;
    end
    centerY = (bbox(2) + bbox(4) / 2) / size(closedMask, 1);
    if centerY > 0.82
        continue;
    end

    ratio = width / max(height, eps);
    if ratio >= 2.0
        plateType = "SRP";
    elseif ratio > 0.6 && ratio < 2.0
        plateType = "DRP";
    else
        continue;
    end

    areaFraction = stats(k).Area / imageArea;
    if areaFraction < 0.0005 || areaFraction > 0.75
        continue;
    end

    x1 = max(1, floor(bbox(1)));
    y1 = max(1, floor(bbox(2)));
    x2 = min(size(originalGray, 2), ceil(bbox(1) + bbox(3)));
    y2 = min(size(originalGray, 1), ceil(bbox(2) + bbox(4)));
    originalPatch = originalGray(y1:y2, x1:x2);
    topHatPatch = workImage(y1:y2, x1:x2);
    meanIntensity = mean(originalPatch(:)) / 255;
    brightDensity = nnz(topHatPatch > graythresh(topHatPatch) * 255) / numel(topHatPatch);
    darknessPrior = max(0.05, 1 - meanIntensity);

    % Prefer dense, solid text clusters with plausible size. This remains a
    % heuristic score, not a learned model.
    ratioPrior = min(ratio / 4.5, 4.5 / max(ratio, eps));
    if plateType == "DRP"
        ratioPrior = min(ratio / 1.2, 1.2 / max(ratio, eps));
    end
    score = sqrt(stats(k).Area) * max(stats(k).Extent, 0.05) * ...
        max(stats(k).Solidity, 0.05) * max(ratioPrior, 0.05) * ...
        darknessPrior * max(brightDensity, 0.02);

    candidateStruct(end + 1).BoundingBox = bbox; %#ok<AGROW>
    candidateStruct(end).Area = stats(k).Area;
    candidateStruct(end).Ratio = ratio;
    candidateStruct(end).PlateType = char(plateType);
    candidateStruct(end).Score = score;
    rows = [rows; k, bbox, stats(k).Area, ratio, double(plateType == "SRP"), score]; %#ok<AGROW>
end

if isempty(candidateStruct)
    error('localize_plate:NoCandidate', ...
        'No SRP/DRP candidate passed the MLS geometric filters.');
end

adjustedScores = [candidateStruct.Score];
for k = 1:numel(candidateStruct)
    ratio = candidateStruct(k).Ratio;
    bbox = candidateStruct(k).BoundingBox;
    width = bbox(3);
    height = bbox(4);

    if strcmp(candidateStruct(k).PlateType, 'SRP')
        srpShape = ratio >= 3.0 && ratio <= 7.0 && width >= 55 && height >= 16;
        if srpShape
            adjustedScores(k) = adjustedScores(k) * 2.0;
        else
            adjustedScores(k) = adjustedScores(k) * 1.25;
        end
    else
        adjustedScores(k) = adjustedScores(k) * 0.45;
    end
end

[~, bestIndex] = max(adjustedScores);
bestCandidate = candidateStruct(bestIndex);
candidateTable = struct2table(candidateStruct);

plateCrop = crop_with_padding(originalImage, bestCandidate.BoundingBox, 6);

debugImages.verticalEdges = verticalEdges;
debugImages.edgeMask = edgeMask;
debugImages.dilatedMask = dilatedMask;
debugImages.closedMask = closedMask;
debugImages.candidateRows = rows;

if showDebug
    figure('Name', 'Stage 2 - Localize Plate', 'NumberTitle', 'off');
    subplot(2, 3, 1); imshow(workImage); title('Preprocessed input');
    subplot(2, 3, 2); imshow(verticalEdges); title('Vertical Sobel magnitude');
    subplot(2, 3, 3); imshow(edgeMask); title('Otsu edge mask');
    subplot(2, 3, 4); imshow(dilatedMask); title('Dilated gaps bridged');
    subplot(2, 3, 5); imshow(closedMask); title('Closed candidate blobs');
    subplot(2, 3, 6); imshow(originalImage); title('Best MLS candidate');
    hold on;
    rectangle('Position', bestCandidate.BoundingBox, 'EdgeColor', 'g', 'LineWidth', 2);
    text(bestCandidate.BoundingBox(1), max(1, bestCandidate.BoundingBox(2) - 8), ...
        sprintf('%s %.2f', bestCandidate.PlateType, bestCandidate.Ratio), ...
        'Color', 'y', 'FontWeight', 'bold');
    hold off;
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
