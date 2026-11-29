const sharp = require("sharp");
const fs = require("fs/promises");
const path = require("path");

const uploadDir = path.join(__dirname, "..", "..", "uploads");
const projectRoot = path.join(__dirname, "..", "..");

async function uploadImage(req, res, next) {
  let tempPath;
  try {
    if (!req.file) {
      return res.status(400).json({
        status: "error",
        message: "Please upload an image.",
      });
    }

    tempPath = req.file.path;

    const metadata = await sharp(tempPath).metadata();
    const isRotated =
      metadata.orientation && metadata.orientation >= 5 && metadata.orientation <= 8;
    const width = isRotated ? metadata.height : metadata.width;
    const height = isRotated ? metadata.width : metadata.height;

    const extensions = {
      jpeg: ".jpg",
      png: ".png",
    };

    if (!extensions[metadata.format]) {
      const error = new Error("Only JPG, JPEG and PNG images are supported.");
      error.status = 400;
      throw error;
    }

    if (!width || !height) {
      const error = new Error("The uploaded image has invalid dimensions.");
      error.status = 400;
      throw error;
    }

    const filename = `input${extensions[metadata.format]}`;

    const finalPath = path.join(uploadDir, filename);
    const existingFiles = await fs.readdir(uploadDir);
    await Promise.all(
      existingFiles
        .filter((existingFile) => existingFile !== req.file.filename)
        .map((existingFile) => fs.unlink(path.join(uploadDir, existingFile))),
    );
    await fs.rename(tempPath, finalPath);
    tempPath = null;

    res.status(201).json({
      status: "success",
      message: "Image uploaded successfully.",
      image: {
        id: path.parse(filename).name,
        originalName: req.file.originalname,
        filename,
        format: metadata.format,
        width,
        height,
        sizeBytes: req.file.size,
        totalPixels: width * height,
        aspectRatio: `${width}:${height}`,
        storagePath: path
          .relative(projectRoot, finalPath)
          .split(path.sep)
          .join("/"),
      },
    });
  } catch (error) {
    next(error);
  } finally {
    if (tempPath) {
      await fs.unlink(tempPath).catch(() => {});
    }
  }
}

module.exports = { uploadImage };
