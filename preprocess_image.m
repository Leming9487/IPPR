function [topHatImage, grayImage, enhancedImage] = preprocess_image(inputImage, showDebug)
%PREPROCESS_IMAGE Prepare an MLS plate image for deterministic localization.
%   [topHatImage, grayImage, enhancedImage] = PREPROCESS_IMAGE(inputImage)
%   converts RGB to grayscale, enhances local contrast with CLAHE, then uses
%   a morphological top-hat transform to emphasize bright white characters
%   and suppress slow background illumination changes.
%
%   Malaysian civilian plates in this project are modeled as white glyphs on
%   a black plate. The top-hat transform extracts objects brighter than their
%   local neighborhood, which is exactly the optical cue produced by the
%   characters.

if nargin < 2
    showDebug = true;
end

if ischar(inputImage) || isstring(inputImage)
    inputImage = imread(inputImage);
end

if ndims(inputImage) == 3
    grayImage = rgb2gray(inputImage);
else
    grayImage = inputImage;
end

grayImage = im2uint8(grayImage);

% adapthisteq improves locally weak strokes without requiring a trained
% illumination model. It is deterministic for the same input and parameters.
enhancedImage = adapthisteq(grayImage);

% The requested [5 13] rectangle roughly matches short bright character
% strokes: low vertical span, wider horizontal span. It removes broad plate
% and lighting regions while retaining compact high-intensity glyph parts.
se = strel('rectangle', [5 13]);
topHatImage = imtophat(enhancedImage, se);

if showDebug
    figure('Name', 'Stage 1 - Preprocess Image', 'NumberTitle', 'off');
    subplot(1, 3, 1); imshow(grayImage); title('Grayscale');
    subplot(1, 3, 2); imshow(enhancedImage); title('CLAHE enhanced');
    subplot(1, 3, 3); imshow(topHatImage); title('Top-hat bright glyphs');
end
end
