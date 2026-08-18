const fs = require('fs');

const tracksConfig = [
  { id: 'German', prefix: 'hockenheim', name: 'Hockenheimring' },
  { id: 'Belgian', prefix: 'spa-francorchamps', name: 'Spa-Francorchamps' },
  { id: 'Monaco', prefix: 'monaco', name: 'Circuit de Monaco' },
  { id: 'Turkish', prefix: 'istanbul', name: 'Istanbul Park' },
  { id: 'Japanese', prefix: 'suzuka', name: 'Suzuka Circuit' },
  { id: 'Bahrain', prefix: 'bahrain', name: 'Bahrain Int. Circuit' },
  { id: 'EmiliaRomagna', prefix: 'imola', name: 'Imola Circuit' },
  { id: 'Hungarian', prefix: 'hungaroring', name: 'Hungaroring' },
  { id: 'Russian', prefix: 'sochi', name: 'Sochi Autodrom' },
  { id: 'Singapore', prefix: 'singapore', name: 'Marina Bay Street Circuit' },
  { id: 'AbuDhabi', prefix: 'yas-marina', name: 'Yas Marina Circuit' },
  { id: 'Austrian', prefix: 'spielberg', name: 'Red Bull Ring' },
  { id: 'British', prefix: 'silverstone', name: 'Silverstone Circuit' },
  { id: 'Canadian', prefix: 'montreal', name: 'Circuit Gilles Villeneuve' },
  { id: 'Dutch', prefix: 'zandvoort', name: 'Circuit Zandvoort' }
];

async function run() {
  console.log('Fetching file list...');
  const res = await fetch('https://api.github.com/repos/julesr0y/f1-circuits-svg/contents/circuits/minimal/white-outline');
  const files = await res.json();
  const fileNames = files.map(f => f.name);

  const results = {};

  for (const t of tracksConfig) {
    // Find the highest version number for the prefix
    const matchingFiles = fileNames.filter(f => f.startsWith(`${t.prefix}-`));
    if (matchingFiles.length === 0) {
      console.log(`No SVG found for ${t.prefix}`);
      continue;
    }
    const latestFile = matchingFiles.sort().pop();
    
    // Fetch raw content
    const rawUrl = `https://raw.githubusercontent.com/julesr0y/f1-circuits-svg/main/circuits/minimal/white-outline/${latestFile}`;
    console.log(`Fetching ${rawUrl}...`);
    const svgRes = await fetch(rawUrl);
    const svgText = await svgRes.text();
    
    // Extract path data
    const match = svgText.match(/<path[^>]*d="([^"]+)"/i);
    if (match) {
      results[t.id] = {
        name: t.name,
        path: match[1]
      };
    } else {
        // try to find polygon or something?
        console.log(`No path found in ${latestFile}`);
    }
  }

  // Create the Javascript string
  let output = `const TRACKS = {\n`;
  for (const [id, data] of Object.entries(results)) {
    output += `  '${id}': { name: '${data.name}', path: "${data.path}" },\n`;
  }
  output += `  default: {
    name: 'Generic Circuit',
    path: "M 50 10 Q 90 10, 80 50 L 60 80 Q 50 90, 40 80 L 20 50 Q 10 10, 50 10"
  }
};`;

  fs.writeFileSync('tracks.js', output);
  console.log('Saved to tracks.js');
}

run();
