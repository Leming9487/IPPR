function [rotatedPlate, rotatedBinary, skewAngle, radonDebug] = correct_skew(plateImage, showDebug)
%CORRECT_SKEW Estimate and remove plate tilt using the Radon transform.
%   [rotatedPlate, rotatedBinary, skewAngle] = CORRECT_SKEW(plateImage)
%   binarizes the cropped plate, estimates dominant text-line orientation
%   with RADON, then rotates the original crop using bilinear interpolation.
%
%   The Radon projection is strongest when integration lines align with the
%   long horizontal structure of the text. We search near 90 degrees because
%   plate baselines should be horizontal after correction.

if nargin < 2
    showDebug = true;
end

if ndims(plateImage) == 3
    grayPlate = rgb2gray(plateImage);
else
    grayPlate = plateImage;
end
grayPlate = im2uint8(grayPlate);

enhancedPlate = adapthisteq(grayPlate);
binaryPlate = imbinarize(enhancedPlate, graythresh(enhancedPlate));

% Ensure foreground is the white character field. If a crop is mostly white
% after thresholding, invert it because the plate background was selected.
if nnz(binaryPlate) > numel(binaryPlate) * 0.55
    binaryPlate = ~binaryPlate;
end
binaryPlate = bwareaopen(binaryPlate, 8);

theta = 75:0.5:105;
[R, xp] = radon(binaryPlate, theta);
projectionEnergy = max(R, [], 1);
[~, maxIndex] = max(projectionEnergy);
dominantTheta = theta(maxIndex);

% A perfectly horizontal text baseline produces a normal near 90 degrees.
% Positive skew means the crop should be rotated counter to that deviation.
skewAngle = dominantTheta - 90;

rotatedPlate = imrotate(plateImage, -skewAngle, 'bilinear', 'crop');
rotatedBinary = imrotate(binaryPlate, -skewAngle, 'bilinear', 'crop') > 0.5;
rotatedBinary = bwareaopen(rotatedBinary, 8);

radonDebug.R = R;
radonDebug.xp = xp;
radonDebug.theta = theta;
radonDebug.projectionEnergy = projectionEnergy;

if showDebug
    figure('Name', 'Stage 3 - Correct Skew', 'NumberTitle', 'off');
    subplot(2, 3, 1); imshow(grayPlate); title('Plate crop');
    subplot(2, 3, 2); imshow(binaryPlate); title('Binary glyphs');
    subplot(2, 3, 3); imagesc(theta, xp, R); colormap(gca, hot);
    title('Radon transform'); xlabel('\theta'); ylabel('x''');
    subplot(2, 3, 4); plot(theta, projectionEnergy, 'LineWidth', 1.5);
    grid on; title(sprintf('Estimated skew %.2f deg', skewAngle));
    xlabel('\theta'); ylabel('Max projection');
    subplot(2, 3, 5); imshow(rotatedPlate); title('Deskewed plate');
    subplot(2, 3, 6); imshow(rotatedBinary); title('Deskewed binary');
end
end
