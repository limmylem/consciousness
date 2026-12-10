/**
 * Regions: minimum age and problem-gambling helplines.
 * VERIFY BEFORE LAUNCH: ages and helpline numbers must be checked against
 * official sources for each region; `verified` stays false until then.
 */
export interface Helpline {
  name: string;
  phone?: string;
  url: string;
  hours?: string;
}

export interface Region {
  id: string;
  name: string;
  minAge: number;
  helplines: Helpline[];
  verified: boolean;
}

export const REGIONS: readonly Region[] = [
  {
    id: 'AU',
    name: 'Australia',
    minAge: 18,
    helplines: [
      {
        name: 'Gambling Help Online',
        phone: '1800 858 858',
        url: 'https://www.gamblinghelponline.org.au',
        hours: '24/7, free and confidential',
      },
    ],
    verified: false,
  },
  {
    id: 'NZ',
    name: 'New Zealand',
    minAge: 20,
    helplines: [
      {
        name: 'Gambling Helpline',
        phone: '0800 654 655',
        url: 'https://www.gamblinghelpline.co.nz',
        hours: '24/7',
      },
    ],
    verified: false,
  },
  {
    id: 'UK',
    name: 'United Kingdom',
    minAge: 18,
    helplines: [
      {
        name: 'National Gambling Helpline (GamCare)',
        phone: '0808 8020 133',
        url: 'https://www.gamcare.org.uk',
        hours: '24/7',
      },
    ],
    verified: false,
  },
  {
    id: 'US',
    name: 'United States',
    minAge: 21,
    helplines: [
      {
        name: 'National Problem Gambling Helpline',
        phone: '1-800-GAMBLER',
        url: 'https://www.ncpgambling.org',
        hours: '24/7',
      },
    ],
    verified: false,
  },
  {
    id: 'CA',
    name: 'Canada',
    minAge: 19,
    helplines: [
      {
        name: 'Responsible Gambling Council (provincial helplines)',
        url: 'https://www.responsiblegambling.org',
      },
    ],
    verified: false,
  },
  {
    id: 'OTHER',
    name: 'Other / not listed',
    minAge: 21,
    helplines: [
      { name: 'Gambling Therapy (international, online)', url: 'https://www.gamblingtherapy.org' },
    ],
    verified: false,
  },
];

export const DEFAULT_REGION = 'AU';

export function regionById(id: string): Region {
  return REGIONS.find((r) => r.id === id) ?? REGIONS[0];
}
